"""Local webcam UI. Frames stay on the local machine and are never saved."""
from __future__ import annotations
import argparse
import json
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS = ROOT / 'runs/multicurrency_release/weights/best.pt'


class Detector:
    def __init__(self, weights, device='cpu', imgsz=416):
        from ultralytics import YOLO
        if not Path(weights).is_file():
            raise ValueError(f'Trained model missing: {weights}. Run scripts/train_multicurrency.py first.')
        self.model = YOLO(str(weights))
        from .reliability import assess
        self.weights = str(Path(weights).resolve())
        self.assessment = assess(weights, self.model.names)
        self.device, self.imgsz = device, imgsz
        self.lock = threading.Lock()
        from .recognition import BanknoteRecognition
        self.recognizer = BanknoteRecognition(self.model.names, self.assessment)
        self.model.predict(__import__('numpy').zeros((imgsz, imgsz, 3), dtype='uint8'), device=device, imgsz=imgsz, verbose=False)

    def predict(self, payload, conf=.5):
        import cv2
        import numpy as np
        from .report import summarize
        frame = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError('Invalid image')
        h, w = frame.shape[:2]
        if h * w > 16_000_000:
            raise ValueError('Image too large; use an image below 16 megapixels.')
        start = time.perf_counter()
        if not self.assessment['ready']:
            return {'width': w, 'height': h, 'detections': [], 'status': 'model_unvalidated',
                    'latency_ms': 0, **summarize([])}
        with self.lock:
            result = self.model.predict(frame, conf=conf, imgsz=self.imgsz, device=self.device, verbose=False, max_det=20)[0]
            detections, status = self.recognizer.recognize(result, conf)
        return {'width': w, 'height': h, 'detections': detections, 'status': status,
                'latency_ms': round((time.perf_counter()-start)*1000), **summarize(detections)}


def serve(weights=DEFAULT_WEIGHTS, host='127.0.0.1', port=8765, device='cpu', open_browser=True):
    detector = Detector(weights, device)
    html = (Path(__file__).parent / 'static/index.html').read_bytes()
    allowed = {f'http://localhost:{port}', f'http://127.0.0.1:{port}'}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def reply(self, status, value, content_type='application/json'):
            body = value if isinstance(value, bytes) else json.dumps(value, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == '/':
                self.reply(200, html, 'text/html; charset=utf-8')
            elif self.path == '/health':
                self.reply(200, {'status': 'ready' if detector.assessment['ready'] else 'model_unvalidated', 'classes': detector.recognizer.class_names, 'device': device, 'weights': detector.weights, 'assessment': detector.assessment, 'supported_classes': detector.recognizer.supported_classes, 'reference_classes': detector.recognizer.reference_classes})
            else:
                self.reply(404, {'error': 'Not found'})

        def do_POST(self):
            if self.path != '/predict':
                return self.reply(404, {'error': 'Not found'})
            if self.headers.get('Origin') not in allowed | {None}:
                return self.reply(403, {'error': 'Local requests only'})
            try:
                length = int(self.headers.get('Content-Length', 0))
                if not 0 < length <= 8_000_000:
                    return self.reply(413, {'error': 'Image must be under 8 MB'})
                self.connection.settimeout(10)
                payload = self.rfile.read(length)
                conf = float(self.headers.get('X-Confidence', '.5'))
                if not .1 <= conf <= .95:
                    raise ValueError('Invalid confidence threshold')
                self.reply(200, detector.predict(payload, conf))
            except (ValueError, TimeoutError) as exc:
                self.reply(400, {'error': str(exc)})
            except Exception:
                self.reply(500, {'error': 'Inference failed; check the server terminal.'})
                import traceback
                traceback.print_exc()

    server = ThreadingHTTPServer((host, port), Handler)
    print(f'Banknote reader ready: http://localhost:{port} (Ctrl+C to stop)', flush=True)
    if open_browser:
        webbrowser.open(f'http://localhost:{port}')
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Local Iranian rial and US dollar webcam reader')
    p.add_argument('--weights', type=Path, default=DEFAULT_WEIGHTS)
    p.add_argument('--port', type=int, default=8765)
    p.add_argument('--device', default='cpu')
    p.add_argument('--no-browser', action='store_true')
    a = p.parse_args()
    try:
        serve(a.weights, port=a.port, device=a.device, open_browser=not a.no_browser)
    except (ValueError, OSError) as exc:
        p.exit(2, str(exc)+'\n')
