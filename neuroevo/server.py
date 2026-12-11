"""Training engine + HTTP bridge.

The engine owns the population. Browser workers (any WebView / headless Chromium / phone browser)
pull batches of genomes, run complete episodes of the game *inside the page* through window.GameAPI,
and push back fitness. JSON/HTTP protocol => the engine can be re-implemented in Rust / C++ unchanged.
"""
import collections, json, os, threading, time
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
import numpy as np

from .nn import layer_sizes, n_params, init_genome
from .ga import Evolver


class Trainer:
    def __init__(self, a):
        self.a = a
        self.lock = threading.Lock()
        self.ready = False
        self.done = False
        self.gen = 0
        self.history = []
        self.best_ever = None
        self.run_dir = os.path.join("runs", a.game)
        os.makedirs(self.run_dir, exist_ok=True)
        self.sizes = None
        self.action = None
        self.pop = None
        self.fit = None
        self.todo = None
        self.issued = {}
        self.seeds = []
        self.evolver = None
        self.rng = np.random.default_rng(a.seed)

    def register(self, obs_size, action):
        with self.lock:
            if self.ready:
                return
            self.action = action
            if isinstance(action, dict) and action.get("type") == "discrete":
                out = int(action["n"])
            elif isinstance(action, dict):
                out = int(np.prod(action.get("shape", [1])))
            else:
                out = int(action)
            self.sizes = layer_sizes(obs_size, self.a.hidden, out)
            np_ = n_params(self.sizes)
            def init_fn():
                return init_genome(self.sizes, self.rng)
            self.evolver = Evolver(
                np_, pop_size=self.a.pop, elite=self.a.elite, tournament=self.a.tournament,
                crossover_rate=self.a.crossover, mut_rate=self.a.mut_rate, mut_sigma=self.a.mut_sigma,
                immigrants=self.a.immigrants, init_fn=init_fn, seed=self.a.seed
            )
            if self.a.resume and self._resume():
                pass
            else:
                self.pop = np.stack([init_fn() for _ in range(self.a.pop)])
                self.gen = 0
                self.history = []
            self._start_gen()
            self.ready = True
            print(f"[engine] game={self.a.game} net={self.sizes} params={np_} pop={self.a.pop}", flush=True)

    def _resume(self):
        try:
            pop = np.load(os.path.join(self.run_dir, "pop.npy"))
            meta = json.load(open(os.path.join(self.run_dir, "meta.json")))
            if list(meta["sizes"]) != self.sizes or pop.shape != (self.a.pop, n_params(self.sizes)):
                return False
            self.pop, self.gen, self.history = pop, meta["gen"], meta["history"]
            bp = os.path.join(self.run_dir, "best.json")
            if os.path.exists(bp):
                self.best_ever = json.load(open(bp))
            print(f"[engine] resumed at generation {self.gen}", flush=True)
            return True
        except Exception:
            return False

    def _start_gen(self):
        self.fit = np.full(len(self.pop), np.nan)
        self.todo = collections.deque(range(len(self.pop)))
        self.issued = {}
        self.seeds = [int(s) for s in self.rng.integers(1, 2**31 - 1, size=self.a.episodes)]

    def next_jobs(self):
        with self.lock:
            if not self.ready:
                return {"wait": True}
            if self.done:
                return {"wait": True, "done": True}
            now = time.time()
            for i, t in list(self.issued.items()):
                if np.isnan(self.fit[i]) and now - t > self.a.timeout:
                    self.todo.append(i)
                    del self.issued[i]
            ids = [self.todo.popleft() for _ in range(min(self.a.batch, len(self.todo)))]
            if not ids:
                return {"wait": True}
            for i in ids:
                self.issued[i] = now
            return {"gen": self.gen, "seeds": self.seeds, "max_steps": self.a.max_steps,
                    "sizes": self.sizes, "action": self.action,
                    "jobs": [{"id": i, "genome": np.round(self.pop[i], 6).tolist()} for i in ids]}

    def submit(self, gen, results):
        with self.lock:
            if not self.ready or gen != self.gen:
                return {"ok": False, "stale": True}
            for r in results:
                i = int(r["id"])
                f = r.get("fitness")
                f = float(f) if isinstance(f, (int, float)) and np.isfinite(f) else 0.0
                if 0 <= i < len(self.fit) and np.isnan(self.fit[i]):
                    self.fit[i] = f
                    self.issued.pop(i, None)
            if not np.isnan(self.fit).any():
                self._finish_gen()
            return {"ok": True}

    def _finish_gen(self):
        best_i = int(np.nanargmax(self.fit))
        best_f = float(self.fit[best_i])
        avg = float(np.nanmean(self.fit))
        self.history.append({"gen": self.gen, "best": best_f, "avg": avg})
        if self.best_ever is None or best_f > self.best_ever.get("fitness", -1e18):
            self.best_ever = {"fitness": best_f, "genome": self.pop[best_i].tolist(),
                              "sizes": self.sizes, "action": self.action, "gen": self.gen}
            with open(os.path.join(self.run_dir, "best.json"), "w") as f:
                json.dump(self.best_ever, f)
        print(f"[gen {self.gen:4d}] best={best_f:.3f}  avg={avg:.3f}  sigma={self.evolver.sigma:.4f}", flush=True)
        if self.a.save_every and (self.gen + 1) % self.a.save_every == 0:
            np.save(os.path.join(self.run_dir, "pop.npy"), self.pop)
            with open(os.path.join(self.run_dir, "meta.json"), "w") as f:
                json.dump({"gen": self.gen + 1, "sizes": self.sizes, "history": self.history}, f)
        self.pop = self.evolver.evolve(self.pop, self.fit)
        self.gen += 1
        if self.a.gens and self.gen >= self.a.gens:
            self.done = True
            print("[engine] finished all generations", flush=True)
            return
        self._start_gen()

    def state(self):
        with self.lock:
            return {"ready": self.ready, "gen": self.gen, "done": self.done,
                    "history": self.history[-100:], "best": self.best_ever,
                    "sizes": self.sizes, "pop": self.a.pop if self.ready else 0}

    def best(self):
        with self.lock:
            return self.best_ever or {}

    def info(self):
        with self.lock:
            return {"game": self.a.game, "sizes": self.sizes, "action": self.action,
                    "pop": self.a.pop, "gen": self.gen, "ready": self.ready}


def make_handler(tr):
    class H(SimpleHTTPRequestHandler):
        def log_message(self, *a): pass

        def _send(self, body, ctype="application/json", code=200):
            try:
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body if isinstance(body, bytes) else body.encode())
            except (BrokenPipeError, ConnectionResetError):
                pass

        def _json(self, obj, code=200):
            self._send(json.dumps(obj).encode(), code=code)

        def do_OPTIONS(self):
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()

        def do_GET(self):
            p = urlparse(self.path).path
            try:
                if p == "/api/job":
                    return self._json(tr.next_jobs())
                if p == "/api/state":
                    return self._json(tr.state())
                if p == "/api/best":
                    return self._json(tr.best())
                if p == "/api/info":
                    return self._json(tr.info())
                if p in ("/", "/index.html"):
                    self.path = "/web/index.html"
                return SimpleHTTPRequestHandler.do_GET(self)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_POST(self):
            p = urlparse(self.path).path
            try:
                n = int(self.headers.get("Content-Length", 0))
                data = json.loads(self.rfile.read(n) or b"{}")
                if p == "/api/register":
                    tr.register(int(data["obs_size"]), data["action"])
                    return self._json({"ok": True})
                if p == "/api/result":
                    return self._json(tr.submit(int(data["gen"]), data.get("results", [])))
                self._send(b"not found", "text/plain", 404)
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as e:
                self._json({"ok": False, "error": str(e)}, 400)

    return H


def serve(a):
    tr = Trainer(a)
    # Serve from project root so /web and /games work
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))) or ".")
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(tr))
    srv.daemon_threads = True
    print(f"[engine] open  http://127.0.0.1:{a.port}/  in a browser (or WebView) to start workers", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[engine] stopped")
