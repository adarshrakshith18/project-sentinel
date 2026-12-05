import os
import io
import time
import queue
import shutil
import hashlib
import logging
import threading
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from collections import defaultdict
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog

import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

try:
    BASE_DIR = Path(__file__).resolve().parent
except NameError:
    BASE_DIR = Path.cwd()

DEFAULT_DIR = BASE_DIR / "storage"
REPORT_DIR = BASE_DIR / "reports"      # reports are saved here, never in the watched folder
POLL_SECONDS = 2
MAX_ROWS = 5000                        # max rows shown in the All Files tab
WORKERS = min(16, (os.cpu_count() or 4) * 2)   # parallel analysis threads

DEFAULT_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)
logging.basicConfig(filename=str(REPORT_DIR / "audit.log"),
                    level=logging.INFO, format="%(asctime)s %(message)s")


# ---------------- Helpers ----------------
def human(size):
    size = float(size)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024:
            return "%.2f %s" % (size, unit)
        size /= 1024
    return "%.2f PB" % size


def fmt_time(ts):
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ts))


def secs(value):
    return "%.3f s" % value


def is_reports_dir(path):
    try:
        return Path(path).resolve() == REPORT_DIR.resolve()
    except OSError:
        return False


def is_stable(path, wait_time=0.5):
    """True when the file size has stopped changing (copy finished)."""
    s1 = path.stat().st_size
    time.sleep(wait_time)
    return s1 == path.stat().st_size and s1 > 0


def iter_files(base):
    """Yield every file under base (including subfolders), skipping the reports folder."""
    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = [d for d in dirnames if not is_reports_dir(Path(dirpath) / d)]
        for fname in filenames:
            yield Path(dirpath) / fname


def detect(data, suffix):
    """Isolation Forest on CSV content (bytes). The original file is never modified."""
    if suffix != ".csv":
        return None
    df = pd.read_csv(io.BytesIO(data))
    num = df.select_dtypes("number").dropna()
    if len(num) < 10:
        return None
    X = StandardScaler().fit_transform(num)
    model = IsolationForest(n_estimators=50, contamination=0.01,
                            random_state=42, n_jobs=1).fit(X)
    out = df.loc[num.index].copy()
    out["score"] = model.decision_function(X)
    return out[model.predict(X) == -1]


def scan_storage(base):
    """Collect full storage details of the folder."""
    files = []                                   # (path, size, mtime)
    problems = []                                # (file, type, detail)
    ext_stats = defaultdict(lambda: [0, 0])      # ext -> [count, size]
    top = {}                                     # name -> [type, size, file_count]
    folder_count = 0

    def on_error(err):
        problems.append((str(err.filename), "Cannot open folder", str(err.strerror)))

    try:
        for entry in base.iterdir():
            if is_reports_dir(entry):
                continue
            top[entry.name] = ["Folder" if entry.is_dir() else "File", 0, 0]
    except OSError as e:
        problems.append((str(base), "Cannot list folder", str(e)))

    for dirpath, dirnames, filenames in os.walk(base, onerror=on_error):
        dirnames[:] = [d for d in dirnames if not is_reports_dir(Path(dirpath) / d)]
        folder_count += len(dirnames)
        rel = Path(dirpath).relative_to(base)
        top_name = rel.parts[0] if rel.parts else None
        for fname in filenames:
            fpath = Path(dirpath) / fname
            try:
                st = fpath.stat()
            except OSError as e:
                problems.append((str(fpath), "Cannot read file info", str(e)))
                continue
            if st.st_size == 0:
                problems.append((str(fpath), "Empty file", "File size is 0 bytes"))
            ext = fpath.suffix.lower() or "(no extension)"
            ext_stats[ext][0] += 1
            ext_stats[ext][1] += st.st_size
            files.append((fpath, st.st_size, st.st_mtime))
            key = top_name if top_name else fname
            if key in top:
                top[key][1] += st.st_size
                top[key][2] += 1

    return {"files": files, "problems": problems, "ext": dict(ext_stats),
            "top": top, "folders": folder_count, "base": base}


# ---------------- Application ----------------
class App:
    def __init__(self, root):
        self.root = root
        root.title("AI Storage Monitor")
        root.geometry("1100x800")

        self.watch_dir = DEFAULT_DIR
        self.q = queue.Queue()
        self.stop_event = threading.Event()
        self.thread = None
        self.scanning = False
        self.error_keys = set()
        self.error_count = 0

        # Session timing state
        self.running = False
        self.t0 = None
        self.start_wall = None
        self.stop_wall = None
        self.stop_offset = None
        self.batch_text = ""
        self.records = []
        self.timing_dirty = False

        # Status
        self.status = tk.StringVar(value="STOPPED")
        ttk.Label(root, textvariable=self.status,
                  font=("Arial", 14, "bold")).pack(pady=(8, 2))
        ttk.Label(root, text="Ctrl+A = Start monitoring    |    "
                             "Ctrl+C = Stop monitoring").pack()
        self.clock_var = tk.StringVar(value="Elapsed: 0.0 s")
        ttk.Label(root, textvariable=self.clock_var,
                  font=("Arial", 12, "bold"), foreground="blue").pack()

        # Folder chooser
        top_row = ttk.Frame(root)
        top_row.pack(fill="x", padx=10, pady=6)
        ttk.Label(top_row, text="Folder:").pack(side="left")
        self.folder_var = tk.StringVar(value=str(self.watch_dir))
        ttk.Entry(top_row, textvariable=self.folder_var, state="readonly",
                  width=70).pack(side="left", padx=6, fill="x", expand=True)
        ttk.Button(top_row, text="Browse...", command=self.choose_folder).pack(side="left")
        ttk.Button(top_row, text="Refresh", command=self.refresh_storage).pack(side="left", padx=4)
        self.existing_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(top_row, text="Analyze existing files on Start",
                        variable=self.existing_var).pack(side="left", padx=8)

        # Disk usage and summary
        self.disk_text = tk.StringVar()
        ttk.Label(root, textvariable=self.disk_text).pack()
        self.bar = ttk.Progressbar(root, length=950, maximum=100)
        self.bar.pack(pady=4)
        self.summary = tk.StringVar()
        ttk.Label(root, textvariable=self.summary,
                  font=("Arial", 10, "bold")).pack(pady=2)
        self.error_text = tk.StringVar(value="Errors / warnings: 0")
        ttk.Label(root, textvariable=self.error_text, foreground="red").pack()

        # Tabs
        self.tabs = ttk.Notebook(root)
        self.tabs.pack(fill="both", expand=True, padx=10, pady=8)

        self.build_timing_tab()

        self.files_tree = self.make_tree(
            "All Files", ("name", "folder", "size", "bytes", "type", "modified"),
            (("File name", 220), ("Location", 280), ("Size", 100),
             ("Bytes", 110), ("Type", 70), ("Last modified", 150)))
        self.large_tree = self.make_tree(
            "Largest Files", ("rank", "path", "size", "bytes", "modified"),
            (("#", 40), ("Full path", 520), ("Size", 100),
             ("Bytes", 110), ("Last modified", 150)))
        self.small_tree = self.make_tree(
            "Smallest Files", ("rank", "path", "size", "bytes", "modified"),
            (("#", 40), ("Full path", 520), ("Size", 100),
             ("Bytes", 110), ("Last modified", 150)))
        self.items_tree = self.make_tree(
            "Folders", ("name", "type", "files", "size", "percent"),
            (("Name", 320), ("Type", 80), ("Files inside", 100),
             ("Size", 120), ("% of total", 100)))
        self.types_tree = self.make_tree(
            "File Types", ("ext", "count", "size", "percent"),
            (("Extension", 200), ("Count", 100), ("Total size", 140), ("% of total", 100)))
        self.errors_tree = self.make_tree(
            "Errors", ("time", "file", "type", "detail"),
            (("Time", 150), ("File / folder", 380), ("Error type", 170), ("Details", 300)))

        log_frame = ttk.Frame(self.tabs)
        self.tabs.add(log_frame, text="Activity Log")
        self.log = tk.Text(log_frame, state="disabled", takefocus=0)
        self.log.pack(fill="both", expand=True)

        # Keyboard shortcuts (work with Caps Lock on or off)
        for key, fn in (("a", self.start), ("c", self.stop)):
            for k in (key, key.upper()):
                root.bind_all("<Control-%s>" % k, self.make_handler(fn))

        root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.refresh_storage()
        self.refresh_timing()
        self.root.after(300, self.poll_queue)
        self.root.after(100, self.tick_clock)

    @staticmethod
    def make_handler(fn):
        def handler(event):
            fn()
            return "break"
        return handler

    def make_tree(self, title, cols, headings, parent=None):
        frame = ttk.Frame(parent) if parent is not None else ttk.Frame(self.tabs)
        if parent is None:
            self.tabs.add(frame, text=title)
        else:
            frame.pack(fill="both", expand=True)
        tree = ttk.Treeview(frame, columns=cols, show="headings")
        for col, (text, width) in zip(cols, headings):
            tree.heading(col, text=text)
            tree.column(col, width=width)
        ysb = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
        xsb = ttk.Scrollbar(frame, orient="horizontal", command=tree.xview)
        tree.configure(yscrollcommand=ysb.set, xscrollcommand=xsb.set)
        ysb.pack(side="right", fill="y")
        xsb.pack(side="bottom", fill="x")
        tree.pack(side="left", fill="both", expand=True)
        return tree

    # ----- Analysis Timing tab -----
    def build_timing_tab(self):
        tab = ttk.Frame(self.tabs)
        self.tabs.add(tab, text="Analysis Timing")

        self.timing_summary = tk.StringVar(value="No analysis yet. Press Ctrl+A to start.")
        ttk.Label(tab, textvariable=self.timing_summary, justify="left",
                  font=("Arial", 10)).pack(anchor="w", padx=6, pady=6)

        btn_row = ttk.Frame(tab)
        btn_row.pack(fill="x", padx=6, pady=2)
        ttk.Button(btn_row, text="Export timing report",
                   command=self.export_timing).pack(side="left")

        holder = ttk.Frame(tab)
        holder.pack(fill="both", expand=True, pady=4)
        self.timing_tree = self.make_tree(
            None, ("no", "name", "size", "start", "end", "dur", "result", "anom"),
            (("#", 40), ("File name", 260), ("Size", 100), ("Started at", 100),
             ("Finished at", 100), ("Analysis time", 110), ("Result", 160),
             ("Abnormal rows", 100)),
            parent=holder)

    def refresh_timing(self):
        rows = sorted(self.records, key=lambda r: r["end"])
        self.timing_tree.delete(*self.timing_tree.get_children())
        for i, r in enumerate(rows, 1):
            self.timing_tree.insert("", "end", values=(
                i, r["name"], human(r["size"]), secs(r["start"]), secs(r["end"]),
                secs(r["dur"]), r["result"], r["anom"]))

        if self.stop_offset is not None:
            elapsed = secs(self.stop_offset)
        elif self.running and self.t0 is not None:
            elapsed = secs(time.perf_counter() - self.t0)
        else:
            elapsed = "-"
        lines = ["Session started: %s   |   Stopped: %s   |   Total elapsed: %s" % (
            self.start_wall or "-",
            self.stop_wall or ("running" if self.running else "-"), elapsed)]
        if self.batch_text:
            lines.append(self.batch_text)

        done = [r for r in rows if r["result"].startswith(("Analyzed", "Hashed"))]
        if done:
            total = sum(r["dur"] for r in done)
            fastest = min(done, key=lambda r: r["dur"])
            slowest = max(done, key=lambda r: r["dur"])
            largest = max(done, key=lambda r: r["size"])
            smallest = min(done, key=lambda r: r["size"])
            lines.append("Files analyzed: %d   |   Sum of analysis times: %s   |   "
                         "Average per file: %s" % (len(done), secs(total), secs(total / len(done))))
            lines.append("Fastest: %s (%s)   |   Slowest: %s (%s)" % (
                fastest["name"], secs(fastest["dur"]), slowest["name"], secs(slowest["dur"])))
            lines.append("Largest: %s (%s)   |   Smallest: %s (%s)" % (
                largest["name"], human(largest["size"]),
                smallest["name"], human(smallest["size"])))
        else:
            lines.append("No completed analysis yet")
        self.timing_summary.set("\n".join(lines))

    def export_timing(self):
        if not self.records:
            self.say("Nothing to export yet")
            return
        out = REPORT_DIR / ("timing_report_%s.csv" % time.strftime("%Y%m%d_%H%M%S"))
        pd.DataFrame(self.records).rename(columns={
            "name": "file", "path": "full_path", "size": "size_bytes",
            "start": "started_at_sec", "end": "finished_at_sec",
            "dur": "analysis_seconds"}).to_csv(out, index=False)
        self.say("Timing report saved: %s" % out)

    def tick_clock(self):
        if self.running and self.t0 is not None:
            self.clock_var.set("Elapsed: %.1f s" % (time.perf_counter() - self.t0))
        self.root.after(100, self.tick_clock)

    # ----- Folder selection -----
    def choose_folder(self):
        chosen = filedialog.askdirectory(title="Select the folder to monitor")
        if not chosen:
            return
        if self.running:
            self.stop()
        self.watch_dir = Path(chosen)
        self.folder_var.set(str(self.watch_dir))
        self.say("Folder changed to: %s" % self.watch_dir)
        self.refresh_storage()

    # ----- Storage scan (worker thread keeps the window responsive) -----
    def refresh_storage(self):
        if self.scanning:
            return
        self.scanning = True
        self.summary.set("Scanning folder, please wait...")
        threading.Thread(target=self.scan_worker, args=(self.watch_dir,),
                         daemon=True).start()

    def scan_worker(self, base):
        data = None
        try:
            data = scan_storage(base)
        except Exception as e:
            self.q.put(("ERROR", str(base), "Scan failed", str(e)))
        self.q.put(("SCAN", data))

    def show_scan(self, data):
        files = data["files"]
        total = sum(s for _, s, _ in files)
        base = data["base"]

        self.files_tree.delete(*self.files_tree.get_children())
        for fpath, size, mtime in sorted(files, key=lambda x: str(x[0]).lower())[:MAX_ROWS]:
            try:
                location = str(fpath.parent.relative_to(base)) or "."
            except ValueError:
                location = str(fpath.parent)
            self.files_tree.insert("", "end", values=(
                fpath.name, location, human(size), "{:,}".format(size),
                fpath.suffix.lower() or "-", fmt_time(mtime)))

        self.large_tree.delete(*self.large_tree.get_children())
        for i, (fpath, size, mtime) in enumerate(
                sorted(files, key=lambda x: -x[1])[:20], 1):
            self.large_tree.insert("", "end", values=(
                i, str(fpath), human(size), "{:,}".format(size), fmt_time(mtime)))

        self.small_tree.delete(*self.small_tree.get_children())
        for i, (fpath, size, mtime) in enumerate(
                sorted(files, key=lambda x: x[1])[:20], 1):
            self.small_tree.insert("", "end", values=(
                i, str(fpath), human(size), "{:,}".format(size), fmt_time(mtime)))

        self.items_tree.delete(*self.items_tree.get_children())
        for name, (typ, size, count) in sorted(data["top"].items(), key=lambda x: -x[1][1]):
            pct = (size / total * 100) if total else 0
            self.items_tree.insert("", "end", values=(
                name, typ, count if typ == "Folder" else 1, human(size), "%.1f%%" % pct))

        self.types_tree.delete(*self.types_tree.get_children())
        for ext, (count, size) in sorted(data["ext"].items(), key=lambda x: -x[1][1]):
            pct = (size / total * 100) if total else 0
            self.types_tree.insert("", "end", values=(
                ext, count, human(size), "%.1f%%" % pct))

        for fname, kind, detail in data["problems"]:
            self.add_error(fname, kind, detail)

        shown = "" if len(files) <= MAX_ROWS else " (first %d shown)" % MAX_ROWS
        self.summary.set("Files: %d%s  |  Subfolders: %d  |  Total size: %s"
                         % (len(files), shown, data["folders"], human(total)))
        try:
            d = shutil.disk_usage(str(base))
            self.bar["value"] = d.used / d.total * 100
            self.disk_text.set("Disk total: %s  |  Used: %s (%.1f%%)  |  Free: %s"
                               % (human(d.total), human(d.used),
                                  d.used / d.total * 100, human(d.free)))
        except OSError as e:
            self.add_error(str(base), "Disk info unavailable", str(e))

    # ----- Errors -----
    def add_error(self, source, kind, detail):
        key = (source, kind, detail)
        if key in self.error_keys:
            return
        self.error_keys.add(key)
        self.error_count += 1
        self.errors_tree.insert("", 0, values=(
            time.strftime("%Y-%m-%d %H:%M:%S"), source, kind, detail))
        self.error_text.set("Errors / warnings: %d" % self.error_count)
        logging.warning("%s | %s | %s", source, kind, detail)
        self.say("ERROR: %s - %s" % (source, kind))

    # ----- Start / Stop -----
    def start(self):
        if self.running:
            self.say("Monitoring is already running")
            return
        if self.thread and self.thread.is_alive():
            self.say("Previous run is still finishing, try again in a moment")
            return
        self.stop_event = threading.Event()      # fresh event for each run
        self.records = []
        self.batch_text = ""
        self.stop_wall = None
        self.stop_offset = None
        self.t0 = time.perf_counter()
        self.start_wall = time.strftime("%H:%M:%S")
        self.running = True
        self.thread = threading.Thread(
            target=self.monitor,
            args=(self.watch_dir, self.existing_var.get(), self.t0, self.stop_event),
            daemon=True)
        self.thread.start()
        self.status.set("RUNNING - monitoring %s" % self.watch_dir)
        self.say("Monitoring STARTED on %s" % self.watch_dir)
        self.refresh_timing()

    def stop(self):
        if not self.running:
            self.say("Monitoring is not running")
            return
        self.stop_offset = time.perf_counter() - self.t0
        self.stop_wall = time.strftime("%H:%M:%S")
        self.running = False
        self.stop_event.set()
        self.clock_var.set("Stopped at: %.3f s" % self.stop_offset)
        self.status.set("STOPPED")
        self.say("Monitoring STOPPED at %.3f s since start" % self.stop_offset)
        self.timing_dirty = True

    def on_close(self):
        self.stop_event.set()
        self.root.destroy()

    # ----- Background monitoring thread -----
    def monitor(self, base, analyze_existing, t0, stop_event):
        pool = ThreadPoolExecutor(max_workers=WORKERS)
        seen = set()
        try:
            existing = []
            try:
                existing = list(iter_files(base))
            except OSError as e:
                self.q.put(("ERROR", str(base), "Initial scan failed", str(e)))

            if analyze_existing:
                self.q.put(("LOG", "Analyzing %d existing files with %d parallel workers..."
                            % (len(existing), WORKERS)))
            else:
                self.q.put(("LOG", "Baseline recorded: %d existing files" % len(existing)))

            pending = set()
            for p in existing:
                try:
                    st = p.stat()
                    seen.add("%s:%d:%d" % (p, st.st_size, int(st.st_mtime)))
                    if analyze_existing:
                        pending.add(pool.submit(self.process, p, st.st_size,
                                                t0, stop_event, False))
                except OSError as e:
                    self.q.put(("ERROR", str(p), "Cannot access file", str(e)))

            # Wait for the first batch, but react quickly to Stop
            total_batch = len(pending)
            while pending and not stop_event.is_set():
                _, pending = wait(pending, timeout=0.1, return_when=FIRST_COMPLETED)
            if total_batch and not stop_event.is_set():
                elapsed = time.perf_counter() - t0
                self.q.put(("BATCH", "Batch: %d files analyzed in %.3f s  (%.1f files per second)"
                            % (total_batch, elapsed, total_batch / elapsed if elapsed else 0)))
            self.q.put(("REFRESH",))

            # Watch for new files
            while not stop_event.is_set():
                try:
                    for p in iter_files(base):
                        if stop_event.is_set():
                            break
                        try:
                            st = p.stat()
                            key = "%s:%d:%d" % (p, st.st_size, int(st.st_mtime))
                            if key in seen:
                                continue
                            seen.add(key)
                            self.q.put(("LOG", "NEW FILE: %s (%s)" % (p.name, human(st.st_size))))
                            pool.submit(self.process, p, st.st_size, t0, stop_event, True)
                        except OSError as e:
                            self.q.put(("ERROR", str(p), "Cannot access file", str(e)))
                except Exception as e:
                    self.q.put(("ERROR", str(base), "Monitor error", str(e)))
                stop_event.wait(POLL_SECONDS)
                self.q.put(("REFRESH",))
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    def process(self, p, size, t0, stop_event, check_stable):
        """Analyze one file (runs in a worker thread) and record start, end and duration."""
        if stop_event.is_set():
            return
        try:
            if check_stable and not is_stable(p):
                return
        except OSError as e:
            self.q.put(("ERROR", str(p), "Cannot access file", str(e)))
            return

        start = time.perf_counter()
        result = "Analyzed"
        anomalies = "-"
        try:
            st1 = p.stat()
            with open(p, "rb") as f:             # read-only, read once
                data = f.read()
            digest = hashlib.sha256(data).hexdigest()

            if len(data) == 0:
                result = "Skipped (empty file)"
            else:
                flagged = detect(data, p.suffix.lower())
                st2 = p.stat()
                if stop_event.is_set():
                    result = "Interrupted"
                elif (st1.st_size, st1.st_mtime) != (st2.st_size, st2.st_mtime):
                    result = "Error: file changed"
                    self.q.put(("ERROR", str(p), "File changed during scan",
                                "Size or modified time changed while analyzing"))
                elif flagged is None:
                    result = "Hashed only (not CSV)" if p.suffix.lower() != ".csv" \
                        else "Hashed only (too few rows)"
                else:
                    flagged.to_csv(REPORT_DIR / ("%s_report.csv" % p.stem), index=False)
                    anomalies = str(len(flagged))
                    self.q.put(("LOG", "ALERT: %s - %s abnormal rows found"
                                % (p.name, anomalies)))
            logging.info("%s | %s | hash=%s", p.name, human(size), digest[:12])
        except Exception as e:
            result = "Error: analysis failed"
            self.q.put(("ERROR", str(p), "Analysis failed", str(e)))
        end = time.perf_counter()
        self.q.put(("RECORD", {
            "name": p.name, "path": str(p), "size": size,
            "start": start - t0, "end": end - t0, "dur": end - start,
            "result": result, "anom": anomalies}))

    # ----- Safe UI updates from threads -----
    def poll_queue(self):
        count = 0
        while not self.q.empty() and count < 500:
            msg = self.q.get()
            count += 1
            kind = msg[0]
            if kind == "LOG":
                self.say(msg[1])
            elif kind == "ERROR":
                self.add_error(msg[1], msg[2], msg[3])
            elif kind == "REFRESH":
                if not self.scanning and self.records_changed_since_scan():
                    self.refresh_storage()
            elif kind == "RECORD":
                self.records.append(msg[1])
                self.timing_dirty = True
            elif kind == "BATCH":
                self.batch_text = msg[1]
                self.say(msg[1])
                self.timing_dirty = True
            elif kind == "SCAN":
                self.scanning = False
                self.last_scan_count = len(self.records)
                if msg[1] is not None:
                    self.show_scan(msg[1])
                else:
                    self.summary.set("Scan failed - see the Errors tab")
        if self.timing_dirty:
            self.timing_dirty = False
            self.refresh_timing()
        self.root.after(300, self.poll_queue)

    def records_changed_since_scan(self):
        return len(self.records) != getattr(self, "last_scan_count", -1)

    def say(self, msg):
        self.log.config(state="normal")
        self.log.insert("end", "%s  %s\n" % (time.strftime("%H:%M:%S"), msg))
        self.log.see("end")
        self.log.config(state="disabled")


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
