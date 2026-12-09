import os, sys, glob, random, time, queue, threading
import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np, librosa, joblib

try:
    import winsound            # Windows only: clip playback and alert beep
except ImportError:
    winsound = None
try:
    import sounddevice as sd   # microphone capture
except Exception:
    sd = None

print("Loading wav2vec2 model (takes a few seconds)...")
from w2v_utils import embed, SR

# ---------------- settings ----------------
ROOT = r"D:\Ruchi\Ruchi_Study\SY_IT-E_Ruchi\EDI\for-rerec\for-rerecorded"      # <-- same ROOT line as in extract_embeddings.py (simulated modes only)

RAISE_T = 0.50        # fake confidence that counts toward raising the alert
CLEAR_T = 0.30        # fake confidence below which counts toward clearing it
NEED_RAISE = 2        # consecutive high chunks needed to raise
NEED_CLEAR = 3        # consecutive low chunks needed to clear

CHUNK_SECONDS = 2.0   # length of each analysed chunk
SILENCE_RMS = 0.004   # live chunks quieter than this are treated as silence (raise it if room noise gets analysed)
ALERT_BEEP = True     # beep when the alert is raised (in live mode the beep can be picked up by the mic)
POPUP_RESULT = True   # show a pop-up window with the final result when a call ends
MAX_BARS = 30         # number of chunks shown in the chart

# simulated calls: one complete REAL call or one complete FAKE call
SIM_CHUNKS = 28       # number of 2 s chunks in a simulated call (max 30 fits the chart)
SEED = 1              # first set of clips; "New test call" increases it
PLAY_AUDIO = True     # play each test clip through the speakers (Windows only)
SHOW_TRUTH = True     # show the true label strip in simulated mode
# ------------------------------------------

bundle = joblib.load("w2v_model.joblib")
sc, clf = bundle["scaler"], bundle["clf"]

# test clips for simulated modes (not fatal if the path is wrong; live mode still works)
POOLS, POOLS_OK = {}, True
for _cls in ("real", "fake"):
    POOLS[_cls] = sorted(glob.glob(os.path.join(ROOT, "testing", _cls, "*.wav")))
    if len(POOLS[_cls]) < SIM_CHUNKS:
        POOLS_OK = False

def pick_call(seed, cls):
    """A complete call made only of clips of one class ('real' or 'fake')."""
    rng = random.Random(seed)
    return [(f, cls) for f in rng.sample(POOLS[cls], SIM_CHUNKS)]

def list_inputs():
    out = []
    if sd is None:
        return out
    try:
        for idx, d in enumerate(sd.query_devices()):
            if d["max_input_channels"] > 0:
                api = sd.query_hostapis(d["hostapi"])["name"]
                out.append((idx, f"{idx}: {d['name']} [{api}]"))
    except Exception:
        pass
    return out

def classify(wav, live):
    """Returns (fake confidence or None if silence, rms)."""
    rms = float(np.sqrt(np.mean(wav ** 2))) if len(wav) else 0.0
    if live:
        if rms < SILENCE_RMS:
            return None, rms
        wav = wav / (np.max(np.abs(wav)) + 1e-9)     # mic audio is much quieter than the dataset clips
    feat = embed(wav.astype(np.float32)).reshape(1, -1)
    return float(clf.predict_proba(sc.transform(feat))[0, 1]), rms

class AlertRule:
    """Raise after NEED_RAISE high chunks, clear after NEED_CLEAR low chunks (hysteresis)."""
    def __init__(self):
        self.alert, self.hi, self.lo = False, 0, 0
    def update(self, p):
        if p is None:                                 # silence changes nothing
            return self.alert, ""
        self.hi = self.hi + 1 if p >= RAISE_T else 0
        self.lo = self.lo + 1 if p < CLEAR_T else 0
        event = ""
        if not self.alert and self.hi >= NEED_RAISE:
            self.alert, event = True, "raised"
        elif self.alert and self.lo >= NEED_CLEAR:
            self.alert, event = False, "cleared"
        return self.alert, event


class App:
    W, H = 720, 250
    L, R, TOP, BOT = 45, 10, 32, 36

    def __init__(self, root):
        self.root = root
        root.title("Deepfake Voice Call Detector")
        root.protocol("WM_DELETE_WINDOW", self.on_close)

        # --- mode and device row ---
        top = tk.Frame(root)
        top.pack(fill="x", padx=10, pady=(8, 0))
        self.mode = tk.StringVar(value="mic" if sd else "sim_real")
        self.radios = []
        for text, val in (("Live microphone", "mic"),
                          ("Simulated REAL call", "sim_real"),
                          ("Simulated FAKE call", "sim_fake")):
            rb = tk.Radiobutton(top, text=text, variable=self.mode, value=val,
                                command=self.mode_changed)
            rb.pack(side="left", padx=(0, 8))
            self.radios.append(rb)
        tk.Label(top, text="Input device:").pack(side="left", padx=(12, 4))
        self.devs = list_inputs()
        self.dev_var = tk.StringVar()
        self.combo = ttk.Combobox(top, textvariable=self.dev_var, width=40, state="readonly",
                                  values=[lbl for _, lbl in self.devs])
        self.combo.pack(side="left")
        if self.devs:
            try:
                default_idx = sd.default.device[0]
            except Exception:
                default_idx = None
            labels = {i: l for i, l in self.devs}
            self.dev_var.set(labels.get(default_idx, self.devs[0][1]))

        # --- banners ---
        self.banner = tk.Label(root, text="", font=("Segoe UI", 20, "bold"), width=36, height=2)
        self.banner.pack(fill="x", padx=10, pady=(8, 2))
        self.verdict = tk.Label(root, text="", font=("Segoe UI", 14, "bold"), height=2)
        self.verdict.pack(fill="x", padx=10)
        self.stats = tk.Label(root, text="", font=("Segoe UI", 10))
        self.stats.pack()
        self.info = tk.Label(root, text="", font=("Segoe UI", 11))
        self.info.pack()

        # --- chart ---
        self.canvas = tk.Canvas(root, width=self.W, height=self.H, bg="white",
                                highlightthickness=1, highlightbackground="#999")
        self.canvas.pack(padx=10, pady=4)
        tk.Label(root, text="Bars: fake confidence per chunk   |   top strip: alert active   |   "
                            "grey tick: silence"
                            + ("   |   bottom strip: true label (simulated modes)" if SHOW_TRUTH else ""),
                 font=("Segoe UI", 9), fg="#555").pack()

        # --- buttons ---
        bar = tk.Frame(root)
        bar.pack(pady=6)
        self.btn_start = tk.Button(bar, text="Start", width=12, command=self.start)
        self.btn_start.pack(side="left", padx=5)
        self.btn_stop = tk.Button(bar, text="Stop", width=12, command=self.stop_clicked, state="disabled")
        self.btn_stop.pack(side="left", padx=5)
        self.btn_new = tk.Button(bar, text="New test call", width=14, command=self.new_call_clicked)
        self.btn_new.pack(side="left", padx=5)
        tk.Button(bar, text="Quit", width=10, command=self.on_close).pack(side="left", padx=5)

        self.logbox = tk.Text(root, height=8, width=86, state="disabled", font=("Consolas", 9))
        self.logbox.pack(padx=10, pady=(0, 10))

        # --- state ---
        self.q = queue.Queue()
        self.stop = threading.Event()
        self.worker = None
        self.run_id = 0
        self.running = False
        self.seed = SEED
        self.sim_chunks = []
        self.reset_session()
        self.mode_changed()
        self.poll()

    # ---------- session ----------
    def reset_session(self):
        self.history = []              # (prob or None, truth, alert_on)
        self.n_total = self.n_speech = self.n_flag = 0
        self.sum_p = 0.0
        self.max_p = 0.0
        self.first_alert = None

    def mode_changed(self):
        if self.running:
            return
        mode = self.mode.get()
        live = mode == "mic"
        self.combo.config(state="readonly" if live else "disabled")
        self.btn_new.config(state="disabled" if live else "normal")
        self.reset_session()
        if live:
            msg = "Ready - press Start and speak, or play audio near the microphone"
            if sd is None:
                msg = "Install the microphone library first: python -m pip install sounddevice"
            elif not self.devs:
                msg = "No input device found"
        elif not POOLS_OK:
            msg = "Test clips not found - check ROOT in the settings"
        else:
            kind = "REAL" if mode == "sim_real" else "FAKE"
            msg = f"Ready - press Start to replay a complete {kind} call"
        self.set_banner(msg, "#dddddd", "#333333")
        self.verdict.config(text="", bg=self.root.cget("bg"))
        self.stats.config(text="")
        self.info.config(text="")
        self.draw()

    # ---------- controls ----------
    def new_call_clicked(self):
        if self.running:
            return
        self.seed += 1
        self.log(f"--- new set of test clips selected (#{self.seed}) ---")
        self.mode_changed()

    def halt_worker(self):
        self.stop.set()
        self.run_id += 1                 # messages from an old worker are ignored
        if winsound:
            try:
                winsound.PlaySound(None, winsound.SND_PURGE)
            except Exception:
                pass
        if self.worker is not None and self.worker.is_alive():
            self.worker.join(timeout=3)

    def set_controls(self, running):
        mode = self.mode.get()
        live = mode == "mic"
        self.btn_start.config(state="disabled" if running else "normal")
        self.btn_stop.config(state="normal" if running else "disabled")
        self.btn_new.config(state="disabled" if (running or live) else "normal")
        self.combo.config(state="readonly" if (live and not running) else "disabled")
        for rb in self.radios:
            rb.config(state="disabled" if running else "normal")

    def start(self):
        if self.running:
            return
        mode = self.mode.get()
        dev = None
        if mode == "mic":
            if sd is None or not self.devs:
                self.set_banner("No microphone available (install sounddevice)", "#f0ad4e", "#333333")
                return
            dev = int(self.dev_var.get().split(":")[0])
        elif not POOLS_OK:
            self.set_banner("Test clips not found - check ROOT in the settings", "#f0ad4e", "#333333")
            return

        self.halt_worker()
        self.reset_session()
        self.stop = threading.Event()
        self.running = True
        self.set_controls(running=True)
        self.set_banner("Listening...", "#fff3cd", "#333333")
        self.verdict.config(text="Call so far: analysing...", bg="#eeeeee", fg="#333333")
        self.stats.config(text="")
        self.draw()

        rid = self.run_id
        if mode == "mic":
            self.log(f"--- live listening started (device {dev}) ---")
            self.worker = threading.Thread(target=self.run_mic, args=(rid, dev, self.stop), daemon=True)
        else:
            cls = "real" if mode == "sim_real" else "fake"
            self.sim_chunks = pick_call(self.seed, cls)
            self.log(f"--- simulated {cls.upper()} call started ({len(self.sim_chunks)} chunks, "
                     f"clip set #{self.seed}) ---")
            self.worker = threading.Thread(target=self.run_sim, args=(rid, self.sim_chunks, self.stop),
                                           daemon=True)
        self.worker.start()

    def stop_clicked(self):
        if not self.running:
            return
        self.stop.set()
        if self.worker is not None:
            self.worker.join(timeout=5)
        self.drain()
        self.finish()

    # ---------- background workers ----------
    def beep(self, short):
        if not (ALERT_BEEP and winsound):
            return
        def _b():
            try:
                if short:
                    winsound.Beep(1000, 350)
                else:
                    for _ in range(3):
                        winsound.Beep(1000, 220)
                        time.sleep(0.05)
            except Exception:
                pass
        threading.Thread(target=_b, daemon=True).start()

    def run_sim(self, rid, chunks, stop):
        rule = AlertRule()
        for i, (path, truth) in enumerate(chunks, 1):
            if stop.is_set():
                return
            t0 = time.time()
            if PLAY_AUDIO and winsound:
                try:
                    winsound.PlaySound(path, winsound.SND_FILENAME | winsound.SND_ASYNC)
                except Exception:
                    pass
            wav, _ = librosa.load(path, sr=SR, mono=True)
            p, _ = classify(wav, live=False)
            alert, event = rule.update(p)
            self.q.put((rid, "chunk", i, p, truth, alert, event))
            if event == "raised":
                self.beep(short=False)
            while time.time() - t0 < CHUNK_SECONDS:
                if stop.is_set():
                    return
                time.sleep(0.05)
        self.q.put((rid, "done"))

    def run_mic(self, rid, dev, stop):
        try:
            sr_dev = int(sd.query_devices(dev)["default_samplerate"])
            blocks = queue.Queue()

            def cb(indata, frames, t, status):
                blocks.put(indata[:, 0].copy())

            need = int(sr_dev * CHUNK_SECONDS)
            buf = np.zeros(0, dtype=np.float32)
            rule = AlertRule()
            i = 0
            with sd.InputStream(device=dev, channels=1, samplerate=sr_dev,
                                dtype="float32", callback=cb):
                while not stop.is_set():
                    try:
                        blk = blocks.get(timeout=0.2)
                    except queue.Empty:
                        continue
                    buf = np.concatenate([buf, blk])
                    while len(buf) >= need and not stop.is_set():
                        chunk, buf = buf[:need], buf[need:]
                        wav = chunk if sr_dev == SR else librosa.resample(chunk, orig_sr=sr_dev, target_sr=SR)
                        p, _ = classify(wav, live=True)
                        i += 1
                        alert, event = rule.update(p)
                        self.q.put((rid, "chunk", i, p, None, alert, event))
                        if event == "raised":
                            self.beep(short=True)
        except Exception as e:
            self.q.put((rid, "error", str(e)))
        self.q.put((rid, "done"))

    # ---------- GUI updates ----------
    def poll(self):
        self.drain()
        self.root.after(100, self.poll)

    def drain(self):
        try:
            while True:
                msg = self.q.get_nowait()
                if msg[0] != self.run_id:
                    continue
                if msg[1] == "chunk":
                    self.on_chunk(*msg[2:])
                elif msg[1] == "error":
                    self.log("ERROR: " + msg[2])
                    self.set_banner("Error - see log below", "#f0ad4e", "#333333")
                    self.finish(error=True)
                elif msg[1] == "done":
                    self.finish()
        except queue.Empty:
            pass

    def on_chunk(self, i, p, truth, alert, event):
        self.history.append((p, truth, alert))
        self.n_total += 1
        if p is not None:
            self.n_speech += 1
            self.sum_p += p
            self.max_p = max(self.max_p, p)
            if p >= RAISE_T:
                self.n_flag += 1
        if event == "raised" and self.first_alert is None:
            self.first_alert = i
        if event == "raised" and not winsound and ALERT_BEEP:
            self.root.bell()

        if alert:
            self.set_banner("ALERT: POSSIBLE DEEPFAKE VOICE", "#d9534f", "white")
        elif p is None:
            self.set_banner("Listening... (silence)", "#eeeeee", "#333333")
        else:
            self.set_banner("Voice looks genuine", "#5cb85c", "white")

        if self.mode.get() != "mic":
            self.info.config(text=f"Chunk {i}/{len(self.sim_chunks)}   |   "
                                  f"fake confidence: {p:.2f}")
        else:
            self.info.config(text=f"Chunk {i}   |   " +
                                  ("silence (not analysed)" if p is None else f"fake confidence: {p:.2f}"))

        if event == "raised":
            self.log(f"chunk {i:3d}: *** ALERT RAISED *** (fake conf {p:.2f})")
        elif event == "cleared":
            self.log(f"chunk {i:3d}: alert cleared (fake conf {p:.2f})")
        elif p is None:
            self.log(f"chunk {i:3d}: silence")
        else:
            self.log(f"chunk {i:3d}: fake conf {p:.2f}"
                     + (f"   [actual: {truth}]" if (truth and SHOW_TRUTH) else ""))
        self.update_verdict()
        self.draw()

    def stats_text(self):
        if not self.n_speech:
            return f"Chunks: {self.n_total}  |  speech analysed: 0"
        pct = 100 * self.n_flag / self.n_speech
        return (f"Chunks: {self.n_total}  |  speech analysed: {self.n_speech}  |  "
                f"flagged as fake: {self.n_flag} ({pct:.0f}%)  |  "
                f"mean confidence: {self.sum_p / self.n_speech:.2f}  |  peak: {self.max_p:.2f}")

    def result_kind(self):
        if self.first_alert is not None:
            return "fake"
        if self.n_speech == 0:
            return "unknown"
        return "real"

    def update_verdict(self):
        """Running verdict while the call is in progress."""
        kind = self.result_kind()
        if kind == "fake":
            self.verdict.config(text=f"Call so far: FAKE VOICE DETECTED (alert at chunk {self.first_alert})",
                                bg="#d9534f", fg="white")
        elif kind == "unknown":
            self.verdict.config(text="Call so far: not enough speech to decide", bg="#eeeeee", fg="#333333")
        else:
            self.verdict.config(text="Call so far: no fake voice detected", bg="#5cb85c", fg="white")
        self.stats.config(text=self.stats_text())

    def finish(self, error=False):
        if not self.running:
            return
        self.running = False
        self.set_controls(running=False)
        if error:
            return

        kind = self.result_kind()
        stats = self.stats_text()
        if kind == "fake":
            result = "THIS CALL WAS FAKE"
            detail = f"A deepfake voice was detected (alert raised at chunk {self.first_alert})."
            self.verdict.config(text=f"FINAL RESULT: {result}", bg="#d9534f", fg="white")
            self.set_banner("CALL RESULT: FAKE", "#d9534f", "white")
        elif kind == "real":
            result = "THIS CALL WAS REAL"
            detail = "No deepfake voice was detected."
            self.verdict.config(text=f"FINAL RESULT: {result}", bg="#5cb85c", fg="white")
            self.set_banner("CALL RESULT: REAL", "#5cb85c", "white")
        else:
            result = "NOT ENOUGH SPEECH TO DECIDE"
            detail = "Too little speech was heard. Try again and speak or play audio closer to the microphone."
            self.verdict.config(text=f"FINAL RESULT: {result}", bg="#eeeeee", fg="#333333")
            self.set_banner("CALL RESULT: UNDECIDED", "#dddddd", "#333333")

        self.stats.config(text=stats)
        self.info.config(text="Call ended. Press Start for another one.")
        self.log("--- call ended ---")
        self.log(f"FINAL RESULT: {result}")
        self.log(stats)
        if POPUP_RESULT:
            body = f"{result}\n\n{detail}\n\n{stats}"
            if kind == "fake":
                messagebox.showwarning("Call result", body)
            else:
                messagebox.showinfo("Call result", body)

    def set_banner(self, text, bg, fg):
        self.banner.config(text=text, bg=bg, fg=fg)

    def log(self, text):
        self.logbox.config(state="normal")
        self.logbox.insert("end", text + "\n")
        self.logbox.see("end")
        self.logbox.config(state="disabled")

    def draw(self):
        c = self.canvas
        c.delete("all")
        plot_top, plot_bot = self.TOP, self.H - self.BOT
        plot_h = plot_bot - plot_top
        bw = (self.W - self.L - self.R) / MAX_BARS

        c.create_line(self.L, plot_top, self.L, plot_bot, fill="#888")
        c.create_line(self.L, plot_bot, self.W - self.R, plot_bot, fill="#888")
        for v in (0.0, 0.5, 1.0):
            c.create_text(self.L - 6, plot_bot - v * plot_h, text=f"{v:.1f}", anchor="e",
                          font=("Segoe UI", 8))
        for v, color, name in ((RAISE_T, "#f0ad4e", "raise"), (CLEAR_T, "#999999", "clear")):
            y = plot_bot - v * plot_h
            c.create_line(self.L, y, self.W - self.R, y, fill=color, dash=(4, 3))
            c.create_text(self.W - self.R - 2, y - 7, text=f"{name} {v:.2f}", anchor="e",
                          font=("Segoe UI", 8), fill=color)

        shown = self.history[-MAX_BARS:]
        offset = len(self.history) - len(shown)       # chart scrolls once the call is longer than MAX_BARS
        for k in range(0, MAX_BARS, 5):
            c.create_text(self.L + k * bw + bw / 2, plot_bot + 8, text=str(offset + k + 1),
                          font=("Segoe UI", 8), fill="#666")
        c.create_text(self.L, 6, text="alert", anchor="w", font=("Segoe UI", 8), fill="#666")

        for k, (p, truth, al) in enumerate(shown):
            x0 = self.L + k * bw + 2
            x1 = self.L + (k + 1) * bw - 2
            if p is None:
                c.create_rectangle(x0, plot_bot - 3, x1, plot_bot, fill="#bbbbbb", outline="")
            else:
                c.create_rectangle(x0, plot_bot - p * plot_h, x1, plot_bot,
                                   fill="#d9534f" if p >= RAISE_T else "#4f81bd", outline="")
            c.create_rectangle(x0, 14, x1, 26, fill="#d9534f" if al else "#e6e6e6", outline="")
            if SHOW_TRUTH and truth:
                c.create_rectangle(x0, plot_bot + 18, x1, plot_bot + 30,
                                   fill="#d9534f" if truth == "fake" else "#5cb85c", outline="")

    def on_close(self):
        self.halt_worker()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()