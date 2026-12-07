"""Serve the HAR dashboard on the laptop receiving CSI."""

from collections import deque
from contextlib import closing
from datetime import datetime, timezone
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import re
import socket
from threading import Event, Lock, Thread
from time import monotonic
import traceback

from .labels import TARGETS, validate_labels
from .receiver import monotonic_us
from .serial_link import RECEIVERS, serial_ports, stream
from .sessions import SERIAL_FORMAT, read_events, read_metadata, record

CSI_TASKS = ("record", "predict", "watch")


def filename(value, extension):
    if not isinstance(value, str) or not re.fullmatch(r"[\w-][\w.-]{0,95}", value):
        raise ValueError("Tên tệp chỉ dùng chữ, số, dấu chấm, gạch ngang hoặc gạch dưới.")
    return value if value.endswith(extension) else value + extension


def available(folder, extension):
    return sorted(path.name for path in folder.glob("*" + extension)
                  if path.is_file() and path.resolve().parent == folder)


def session_choices(folder):
    choices = []
    for name in available(folder, ".jsonl"):
        try:
            with (folder / name).open(encoding="utf-8") as handle:
                metadata = read_metadata(handle)
        except (OSError, ValueError):
            continue
        if metadata["format"] == SERIAL_FORMAT:
            choices.append({"name": name, "label": metadata["label"], "location": metadata.get("location")})
    return choices


def events_until_stopped(source, stop):
    for event in source:
        if stop.is_set():
            break
        yield event


class Dashboard:
    def __init__(self):
        self.sessions = Path("data/sessions/serial").resolve()
        self.models = Path("artifacts/serial").resolve()
        self.lock = Lock()
        self.job = None
        self.worker = None
        self.stop = Event()
        self.csi = {}
        self.counts = {}

    def snapshot(self):
        with self.lock:
            job = dict(self.job) if self.job else None
            if job is not None:
                job.setdefault("elapsed", round(monotonic() - self.started))
        return {"job": job, "sessions": session_choices(self.sessions),
                "models": available(self.models, ".joblib")}

    def csi_snapshot(self):
        from .pipeline import ACTIVE

        with self.lock:
            elapsed = ((self.csi_ended or monotonic_us()) - self.csi_started) / 1_000_000 if self.csi else 0
            return {"elapsed": elapsed, "bins": [int((index + 32) % 64 - 32) for index in ACTIVE], "nodes": {
                    node: {"latest": latest, "history": list(history), "frames": self.counts[node]}
                for node, (latest, history) in self.csi.items()
            }}

    def observe(self, source):
        from .pipeline import amplitudes

        for now, item in events_until_stopped(source, self.stop):
            if item is not None:
                _, frame = item
                seconds = (now - self.csi_started) / 1_000_000
                previous = self.csi.get(frame.node)
                with self.lock:
                    self.counts[frame.node] = self.counts.get(frame.node, 0) + 1
                if previous is None or seconds - previous[0]["seconds"] >= 0.1:
                    values = amplitudes(frame).tolist()
                    latest = {"seconds": seconds, "amplitudes": values,
                              "rssi": frame.rssi, "channel": frame.channel,
                              "queue_dropped": frame.queue_dropped}
                    with self.lock:
                        history = previous[1] if previous else deque(maxlen=101)
                        history.append((seconds, sum(values) / len(values)))
                        self.csi[frame.node] = latest, history
            yield now, item

    def watch(self, ports):
        with closing(stream(ports)) as source:
            for _ in self.observe(source):
                pass
        return {}

    def start(self, kind, data):
        path = None
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
        if kind in CSI_TASKS:
            ports = data.get("ports")
            if (not isinstance(ports, list) or len(ports) != 2
                    or any(not isinstance(port, str) for port in ports) or ports[0] == ports[1]):
                raise ValueError("Chọn hai cổng USB khác nhau cho RX1 và RX2.")
            available_ports = {item["device"] for item in serial_ports()}
            if any(port not in available_ports for port in ports):
                raise ValueError("Cổng USB không còn khả dụng. Hãy quét lại USB.")
        if kind == "record":
            label = data.get("label")
            location = data.get("location", "")
            validate_labels(label, location)
            seconds = data.get("seconds")
            if (type(seconds) not in (int, float) or not 0.1 <= seconds <= 86400
                    or not math.isfinite(seconds)):
                raise ValueError("Thời lượng phải nằm trong khoảng 0,1–86.400 giây.")
            default = "--".join(filter(None, (label, location, stamp)))
            path = self.sessions / filename(data.get("output") or default, ".jsonl")
            work = partial(self.capture, path, label, location, seconds, ports)
        elif kind == "train":
            names = data.get("sessions")
            choices = {choice["name"] for choice in session_choices(self.sessions)}
            if not isinstance(names, list) or not names or any(
                    not isinstance(name, str) or name not in choices for name in names):
                raise ValueError("Chọn các phiên thu để huấn luyện.")
            target = data.get("target")
            if target not in TARGETS:
                raise ValueError("Chọn mục tiêu huấn luyện.")
            features = data.get("features", "per-subcarrier")
            if features not in ("per-subcarrier", "phase1", "ruview"):
                raise ValueError("Chọn bộ đặc trưng huấn luyện hợp lệ.")
            path = self.models / filename(data.get("output") or f"{target}--{stamp}", ".joblib")
            work = partial(self.fit, [self.sessions / name for name in names], path, target,
                           phase1=features == "phase1", ruview=features == "ruview")
        elif kind == "predict":
            name = data.get("model")
            if name not in available(self.models, ".joblib"):
                raise ValueError("Chọn mô hình để dự đoán.")
            calibrate = data.get("calibrate", True)
            if type(calibrate) is not bool:
                raise ValueError("Chọn bật hoặc tắt hiệu chỉnh.")
            path = self.models / name
            work = partial(self.predict, path, ports, calibrate=calibrate)
        elif kind == "watch":
            work = partial(self.watch, ports)
        else:
            raise ValueError("Không tìm thấy tác vụ.")

        with self.lock:
            if self.worker and self.worker.is_alive():
                raise ValueError("Đang có tác vụ chạy.")
            if kind == "record" and (path.exists() or path.is_symlink()):
                raise ValueError("Tệp đã tồn tại. Hãy chọn tên khác.")
            if kind == "train" and (path.is_symlink() or (path.exists() and not path.is_file())):
                raise ValueError("Tên mô hình không trỏ tới tệp hợp lệ.")
            self.stop.clear()
            self.started = monotonic()
            if kind in CSI_TASKS:
                self.csi.clear()
                self.counts.clear()
                self.csi_started = monotonic_us()
                self.csi_ended = None
            self.job = {"kind": kind, "state": "running"}
            self.worker = Thread(target=self.run, args=(work,))
            self.worker.start()

    def run(self, work):
        try:
            result = work()
            stopped = self.job["kind"] in CSI_TASKS and self.stop.is_set()
            update = {"state": "stopped" if stopped else "done", "result": result}
        except Exception as error:
            traceback.print_exc()
            update = {"state": "error", "error": str(error)}
        with self.lock:
            if self.job["kind"] in CSI_TASKS:
                self.csi_ended = monotonic_us()
            self.job.update(update, elapsed=round(monotonic() - self.started))

    def stop_capture(self):
        with self.lock:
            if not self.job or self.job["state"] not in ("running", "stopping"):
                return
            if self.job["kind"] not in CSI_TASKS:
                raise ValueError("Đợi tác vụ hiện tại hoàn tất.")
            self.job["state"] = "stopping"
            self.stop.set()

    def capture(self, path, label, location, seconds, ports):
        from .pipeline import windows

        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(stream(ports)) as source:
            count = record(path, label, self.observe(source), seconds, location=location)
        if not count:
            path.unlink()
            if self.stop.is_set():
                return {}
            raise ValueError("Chưa nhận được CSI. Kiểm tra Sender và hai cổng USB.")
        with path.open(encoding="utf-8") as handle:
            read_metadata(handle)
            usable = sum(1 for _ in windows(read_events(handle, serial=True), RECEIVERS))
        return {"session": path.name, "frames": count, "usable_windows": usable}

    def fit(self, paths, output, target, *, phase1=False, ruview=False):
        from .training import train

        return {"model": output.name, "target": target,
                **train(paths, output, target=target, overwrite=True, phase1=phase1, ruview=ruview)}

    def predict(self, path, ports, *, calibrate=True):
        from .pipeline import PHASE1_SCHEMA
        from .prediction import CALIBRATION_SECONDS, live_predictions, load_bundle

        def calibration_status(remaining):
            with self.lock:
                self.job["calibration_remaining"] = remaining

        bundle = load_bundle(path, serial=True)
        if calibrate and bundle["schema"] != PHASE1_SCHEMA:
            calibration_status(CALIBRATION_SECONDS)
        count = 0
        with closing(stream(ports)) as source:
            for prediction in live_predictions(bundle, self.observe(source),
                                               calibration_status=calibration_status, calibrate=calibrate):
                count += 1
                with self.lock:
                    self.job["prediction"] = {**prediction, "target": bundle.get("target")}
        return {"windows": count}

ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/dashboard.css": ("dashboard.css", "text/css; charset=utf-8"),
    "/dashboard.js": ("dashboard.js", "text/javascript; charset=utf-8"),
}


class Handler(BaseHTTPRequestHandler):
    def __init__(self, *args, dashboard, **kwargs):
        self.dashboard = dashboard
        super().__init__(*args, **kwargs)

    def respond(self, status, body, content_type="application/json; charset=utf-8"):
        if isinstance(body, dict):
            body = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(body)

    def local_request(self):
        address = self.connection.getsockname()[0]
        addresses = (address, "localhost") if address == "127.0.0.1" else (address,)
        hosts = {f"{host}:{self.server.server_port}" for host in addresses}
        host = self.headers.get("Host")
        origin = self.headers.get("Origin")
        if host in hosts and origin in (None, f"http://{host}"):
            return True
        self.respond(403, {"error": "Chỉ truy cập từ địa chỉ web cục bộ."})
        return False

    def do_GET(self):
        if not self.local_request():
            return
        if self.path == "/api/state":
            self.respond(200, self.dashboard.snapshot())
        elif self.path == "/api/csi":
            self.respond(200, self.dashboard.csi_snapshot())
        elif self.path == "/api/ports":
            try:
                self.respond(200, {"ports": serial_ports()})
            except (OSError, ValueError) as error:
                self.respond(200, {"ports": [], "error": str(error)})
        elif self.path in ASSETS:
            name, content_type = ASSETS[self.path]
            self.respond(200, Path(__file__).with_name("web_assets").joinpath(name).read_bytes(),
                         content_type)
        else:
            self.respond(404, {"error": "Không tìm thấy trang."})

    def do_POST(self):
        if not self.local_request():
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if self.headers.get_content_type() != "application/json" or not 0 < size <= 65536:
                raise ValueError("Yêu cầu JSON không hợp lệ.")
            data = json.loads(self.rfile.read(size))
            if not isinstance(data, dict):
                raise ValueError("Yêu cầu JSON không hợp lệ.")
            kind = self.path.removeprefix("/api/")
            if self.path == "/api/stop":
                self.dashboard.stop_capture()
            elif self.path in ("/api/record", "/api/train", "/api/predict", "/api/watch"):
                self.dashboard.start(kind, data)
            else:
                self.respond(404, {"error": "Không tìm thấy tác vụ."})
                return
        except (OSError, ValueError) as error:
            self.respond(400, {"error": str(error)})
            return
        self.respond(200, self.dashboard.snapshot())

    def log_message(self, format, *args):
        if self.path not in ("/api/state", "/api/csi"):
            super().log_message(format, *args)


def serve(port, *, lan=False, open_browser=False):
    dashboard = Dashboard()
    handler = partial(Handler, dashboard=dashboard)
    with ThreadingHTTPServer(("0.0.0.0" if lan else "127.0.0.1", port), handler) as server:
        port = server.server_port
        local_url = f"http://127.0.0.1:{port}"
        print(f"HAR web: {local_url}", flush=True)
        if lan:
            try:
                interfaces = socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET, socket.SOCK_STREAM)
            except OSError:
                interfaces = []
            addresses = sorted({address[0] for *_, address in interfaces if not address[0].startswith("127.")})
            for address in addresses:
                print(f"LAN: http://{address}:{port}", flush=True)
            if not addresses:
                print(f"LAN: use ipconfig to find the Wi-Fi IPv4 address (port {port}).", flush=True)
        if open_browser:
            import webbrowser

            webbrowser.open(local_url)
        try:
            server.serve_forever()
        finally:
            dashboard.stop.set()
            if dashboard.worker:
                dashboard.worker.join()
