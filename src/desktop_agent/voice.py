"""Jalon 3 : pipeline vocal local 0 VRAM (PipeWire + VAD adaptatif ou PTT + Cohere CPU + barge-in).

- Worker : ~/.local/share/voxtype/workers/transcribe-0.6.0/voxtype-gguf-worker
- Modèle : ~/.local/share/voxtype/models/cohere-transcribe-2.0-nano-Q8_0.gguf (~40 ms CPU Zen 4, 0 VRAM)
- Audio  : pw-record --format=s16 --rate=16000 --channels=1 - (aucun fichier audio persisté sur disque)
- VAD    : calibration automatique du plancher de bruit au démarrage (évite les blocages sur micro bruyant)
- PTT    : option push-to-talk via evdev (latence fin de parole = 0 ms, zéro faux déclenchement)
"""

from __future__ import annotations

import array
import collections
import json
import math
import os
import selectors
import shutil
import struct
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from desktop_agent.policy import KillSwitch

DEFAULT_WORKER_BIN = Path.home() / ".local/share/voxtype/workers/transcribe-0.6.0/voxtype-gguf-worker"
DEFAULT_COHERE_MODEL = Path.home() / ".local/share/voxtype/models/cohere-transcribe-2.0-nano-Q8_0.gguf"

SAMPLE_RATE = 16000
FRAME_MS = 20
FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000  # 320 samples
FRAME_BYTES = FRAME_SAMPLES * 2  # int16 mono -> 640 bytes


@dataclass(slots=True)
class TranscriptionResult:
    text: str
    audio_ms: float
    stt_ms: float


class CohereWorkerSTT:
    """Client persistant vers `voxtype-gguf-worker` en mode CPU (0 VRAM)."""

    def __init__(
        self,
        *,
        worker_bin: Path | str = DEFAULT_WORKER_BIN,
        model_path: Path | str = DEFAULT_COHERE_MODEL,
        language: str = "fr",
        threads: int = 8,
        style: str = "clean",
    ) -> None:
        self.worker_bin = Path(worker_bin)
        self.model_path = Path(model_path)
        self.language = language
        self.threads = threads
        self.style = style
        self._proc: subprocess.Popen[bytes] | None = None
        self._lock = threading.Lock()
        self.load_ms: float = 0.0

    def start(self, *, ready_timeout_s: float = 15.0) -> float:
        if self._proc is not None and self._proc.poll() is None:
            return self.load_ms
        if not self.worker_bin.exists():
            raise FileNotFoundError(f"Worker STT introuvable: {self.worker_bin}")
        if not self.model_path.exists():
            raise FileNotFoundError(f"Modèle Cohere GGUF introuvable: {self.model_path}")

        cfg = json.dumps(
            {
                "model": str(self.model_path),
                "language": self.language,
                "gguf_backend": "cpu",
                "threads": self.threads,
            }
        )
        env = os.environ.copy()
        env["VOXTYPE_COHERE_STYLE"] = self.style

        t0 = time.perf_counter()
        proc = subprocess.Popen(
            [str(self.worker_bin), "--engine", "cohere", "--config-json", cfg],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )
        assert proc.stdout is not None
        ready_line: list[bytes] = []

        def _read_ready() -> None:
            assert proc.stdout is not None
            ready_line.append(proc.stdout.readline())

        t = threading.Thread(target=_read_ready, daemon=True)
        t.start()
        t.join(timeout=ready_timeout_s)
        if not ready_line or ready_line[0].strip() != b"READY":
            stderr_out = ""
            if proc.poll() is not None and proc.stderr is not None:
                stderr_out = proc.stderr.read().decode("utf-8", errors="replace").strip()
            proc.kill()
            got = ready_line[0].decode("utf-8", errors="replace").strip() if ready_line else "<timeout>"
            raise RuntimeError(f"Worker Cohere non prêt (reçu={got!r}, stderr={stderr_out!r})")

        self._proc = proc
        self.load_ms = (time.perf_counter() - t0) * 1000.0
        return self.load_ms

    def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.close()
                self._proc.wait(timeout=2.0)
            except Exception:
                self._proc.kill()
            self._proc = None

    def transcribe_pcm_s16(self, pcm_s16: bytes) -> TranscriptionResult:
        """Transcrit un buffer PCM 16-bit LE 16 kHz mono en float32 via le worker persistant."""
        if self._proc is None or self._proc.poll() is not None:
            self.start()
        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None

        n_samples = len(pcm_s16) // 2
        audio_ms = (n_samples / SAMPLE_RATE) * 1000.0
        if n_samples == 0:
            return TranscriptionResult(text="", audio_ms=0.0, stt_ms=0.0)

        samples_i16 = array.array("h")
        samples_i16.frombytes(pcm_s16[: n_samples * 2])
        samples_f32 = array.array("f", (s / 32768.0 for s in samples_i16))

        t0 = time.perf_counter()
        with self._lock:
            header = struct.pack("<I", n_samples)
            self._proc.stdin.write(header)
            self._proc.stdin.write(samples_f32.tobytes())
            self._proc.stdin.flush()
            raw_reply = self._proc.stdout.readline()

        stt_ms = (time.perf_counter() - t0) * 1000.0
        if not raw_reply:
            raise RuntimeError("Worker Cohere fermé de manière inattendue")
        payload = json.loads(raw_reply.decode("utf-8", errors="replace"))
        if not payload.get("ok"):
            raise RuntimeError(f"Erreur STT Cohere: {payload.get('error', 'unknown')}")
        return TranscriptionResult(
            text=str(payload.get("text", "")).strip(),
            audio_ms=audio_ms,
            stt_ms=stt_ms,
        )


class EnergyVAD:
    """VAD énergétique adaptatif (20 ms/trame, pre-roll 200 ms, fin de parole 300 ms).

    Si `auto_calibrate_frames > 0`, mesure le bruit ambiant sur les premières trames
    (ex. 25 trames = 0,5 s) et ajuste le seuil automatiquement.
    """

    def __init__(
        self,
        *,
        threshold_rms: float = 0.008,
        auto_calibrate_frames: int = 0,
        noise_multiplier: float = 4.0,
        min_margin: float = 0.006,
        pre_roll_frames: int = 10,
        start_trigger_frames: int = 2,
        end_silence_frames: int = 22,
        min_speech_frames: int = 8,
        max_utterance_frames: int = 350,
    ) -> None:
        self.threshold_rms = threshold_rms
        self._auto_calibrate_frames = auto_calibrate_frames
        self._cal_samples: list[float] = []
        self.noise_floor: float = threshold_rms / max(noise_multiplier, 1.0)
        self.noise_multiplier = noise_multiplier
        self.min_margin = min_margin
        self.calibrated: bool = auto_calibrate_frames <= 0

        self.pre_roll: collections.deque[bytes] = collections.deque(maxlen=pre_roll_frames)
        self.start_trigger_frames = start_trigger_frames
        self.end_silence_frames = end_silence_frames
        self.min_speech_frames = min_speech_frames
        self.max_utterance_frames = max_utterance_frames

        self._in_speech = False
        self._voiced_streak = 0
        self._silence_streak = 0
        self._buffer: list[bytes] = []

    @property
    def in_speech(self) -> bool:
        return self._in_speech

    def feed(self, frame_s16: bytes) -> tuple[bool, bytes | None]:
        """Traite une trame de 20 ms. Retourne `(speech_started_now, utterance_or_None)`."""
        rms = frame_rms_s16(frame_s16)

        if not self.calibrated:
            self._cal_samples.append(rms)
            if len(self._cal_samples) >= self._auto_calibrate_frames:
                # Utiliser le 75e percentile pour ignorer les pics brefs mais couvrir le bruit continu
                ordered = sorted(self._cal_samples)
                p75 = ordered[int(len(ordered) * 0.75)]
                self.noise_floor = p75
                self.threshold_rms = max(
                    self.threshold_rms,
                    p75 * self.noise_multiplier,
                    p75 + self.min_margin,
                )
                self.calibrated = True
            return (False, None)

        voiced = rms >= self.threshold_rms
        started_now = False

        if not self._in_speech:
            self.pre_roll.append(frame_s16)
            # Suivi très lent du plancher de bruit quand on ne parle pas
            if not voiced:
                self.noise_floor = 0.98 * self.noise_floor + 0.02 * rms
                self._voiced_streak = 0
            else:
                self._voiced_streak += 1
                if self._voiced_streak >= self.start_trigger_frames:
                    self._in_speech = True
                    self._silence_streak = 0
                    self._buffer = list(self.pre_roll)
                    self.pre_roll.clear()
                    started_now = True
            return (started_now, None)

        self._buffer.append(frame_s16)
        if voiced:
            self._silence_streak = 0
        else:
            self._silence_streak += 1

        if (
            self._silence_streak >= self.end_silence_frames
            or len(self._buffer) >= self.max_utterance_frames
        ):
            frames = self._buffer
            self._buffer = []
            self._in_speech = False
            self._voiced_streak = 0
            self._silence_streak = 0
            if len(frames) >= self.min_speech_frames:
                return (False, b"".join(frames))
        return (False, None)


def frame_rms_s16(frame_s16: bytes) -> float:
    n = len(frame_s16) // 2
    if n <= 0:
        return 0.0
    arr = array.array("h")
    arr.frombytes(frame_s16[: n * 2])
    acc = 0.0
    for s in arr:
        v = s / 32768.0
        acc += v * v
    return math.sqrt(acc / n)


class VoiceLoop:
    """Écoute micro PipeWire continue (VAD adaptatif OU push-to-talk evdev) + barge-in."""

    def __init__(
        self,
        stt: CohereWorkerSTT,
        on_utterance: Callable[[TranscriptionResult], None],
        *,
        kill_switch: KillSwitch | None = None,
        vad: EnergyVAD | None = None,
        ptt_key: str | None = None,
        on_status: Callable[[str], None] | None = None,
    ) -> None:
        self.stt = stt
        self.on_utterance = on_utterance
        self.kill_switch = kill_switch
        self.vad = vad or EnergyVAD(auto_calibrate_frames=25)
        self.ptt_key = ptt_key.upper() if ptt_key else None
        self.on_status = on_status
        self._stop = threading.Event()
        self._busy = threading.Event()
        self._ptt_held = threading.Event()
        self.paused: bool = False

    def stop(self) -> None:
        self._stop.set()

    def _emit(self, msg: str) -> None:
        if self.on_status:
            self.on_status(msg)

    def run_forever(self) -> None:
        rec_cmd = _find_recorder_cmd()
        load_ms = self.stt.start()
        self._emit(f"[STT] Cohere nano CPU prêt en {load_ms:.0f} ms (0 VRAM)")

        ptt_thread: threading.Thread | None = None
        if self.ptt_key:
            ptt_thread = threading.Thread(
                target=self._watch_ptt_key,
                args=(self.ptt_key,),
                name="evdev-ptt",
                daemon=True,
            )
            ptt_thread.start()
            self._emit(f"[PTT] Maintiens {self.ptt_key} pour parler, relâche pour exécuter (latence fin de parole = 0 ms)")
        else:
            self._emit("[VAD] Calibration du bruit micro (0,5 s de silence)...")

        proc = subprocess.Popen(
            rec_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        assert proc.stdout is not None
        cal_announced = self.vad.calibrated
        ptt_buf: list[bytes] = []
        was_held = False

        try:
            while not self._stop.is_set():
                frame = _read_exact_stream(proc.stdout, FRAME_BYTES)
                if frame is None:
                    break

                if self.ptt_key:
                    held = self._ptt_held.is_set()
                    if held and not was_held:
                        ptt_buf = []
                        if self._busy.is_set() and self.kill_switch is not None:
                            self.kill_switch.trigger("voice_barge_in")
                        self._emit("[PTT] Écoute...")
                    if held:
                        ptt_buf.append(frame)
                    elif was_held and ptt_buf:
                        pcm = b"".join(ptt_buf)
                        ptt_buf = []
                        self._transcribe_and_dispatch(pcm)
                    was_held = held
                    continue

                started, utterance = self.vad.feed(frame)
                if not cal_announced and self.vad.calibrated:
                    cal_announced = True
                    self._emit(
                        f"[VAD] Prêt (plancher bruit={self.vad.noise_floor:.4f}, seuil={self.vad.threshold_rms:.4f}). Parle !"
                    )
                if started:
                    if self._busy.is_set() and self.kill_switch is not None:
                        self.kill_switch.trigger("voice_barge_in")
                    self._emit("[VAD] Parole détectée...")
                if utterance is not None:
                    self._transcribe_and_dispatch(utterance)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=2.0)
            except Exception:
                proc.kill()
            if ptt_thread:
                ptt_thread.join(timeout=0.5)

    def _transcribe_and_dispatch(self, pcm: bytes) -> None:
        res = self.stt.transcribe_pcm_s16(pcm)
        if not res.text:
            self._emit(f"[STT] ({res.audio_ms:.0f}ms audio -> {res.stt_ms:.0f}ms) vide")
            return

        ctrl = match_voice_control(res.text)
        if ctrl == "stop":
            self._emit(f"[VOIX] \"{res.text}\" -> Arrêt demandé de Desktop Agent.")
            self.stop()
            return
        if ctrl == "pause":
            self.paused = True
            self._emit(
                f"[VOIX] \"{res.text}\" -> Écoute EN PAUSE (dis \"reprends l'écoute\" pour réactiver)."
            )
            return
        if ctrl == "resume":
            self.paused = False
            self._emit(f"[VOIX] \"{res.text}\" -> Écoute REPRISE.")
            return
        if self.paused:
            self._emit(f"[PAUSE] Ignoré: \"{res.text}\"")
            return

        if self.kill_switch is not None:
            self.kill_switch.reset()
        self._dispatch(res)

    def _dispatch(self, result: TranscriptionResult) -> None:
        def _worker() -> None:
            self._busy.set()
            try:
                self.on_utterance(result)
            finally:
                self._busy.clear()

        threading.Thread(target=_worker, name="voice-dispatch", daemon=True).start()

    def _watch_ptt_key(self, key_name: str) -> None:
        import evdev  # type: ignore[import-not-found]

        code_name = key_name if key_name.startswith("KEY_") else f"KEY_{key_name}"
        target_code = getattr(evdev.ecodes, code_name, None)
        if target_code is None:
            self._emit(f"[WARN] Touche PTT inconnue: {code_name}")
            return

        devices = []
        for path in evdev.list_devices():
            try:
                dev = evdev.InputDevice(path)
                if "dotool" in (dev.name or "").lower():
                    dev.close()
                    continue
                keys = dev.capabilities().get(evdev.ecodes.EV_KEY, [])
                if target_code in keys:
                    devices.append(dev)
                else:
                    dev.close()
            except Exception:
                continue

        sel = selectors.DefaultSelector()
        for dev in devices:
            try:
                sel.register(dev, selectors.EVENT_READ)
            except Exception:
                pass
        try:
            while not self._stop.is_set():
                for key, _ in sel.select(timeout=0.1):
                    dev = key.fileobj
                    try:
                        for ev in dev.read():  # type: ignore[attr-defined]
                            if ev.type == evdev.ecodes.EV_KEY and ev.code == target_code:
                                if ev.value == 1:
                                    self._ptt_held.set()
                                elif ev.value == 0:
                                    self._ptt_held.clear()
                    except OSError:
                        pass
        finally:
            sel.close()
            for dev in devices:
                try:
                    dev.close()
                except Exception:
                    pass


def match_voice_control(text: str) -> str | None:
    """Détecte les commandes vocales de contrôle du micro (pause / reprise / arrêt)."""
    low = " ".join(text.strip().lower().split()).rstrip(".!?,;: ")
    if low in (
        "pause écoute",
        "pause micro",
        "en pause",
        "mets en pause l'écoute",
        "met en pause l'écoute",
        "arrête d'écouter",
        "arrete d'ecouter",
        "stop écoute",
        "stop micro",
        "mode silencieux",
        "silence",
    ):
        return "pause"
    if low in (
        "reprends l'écoute",
        "reprend l'écoute",
        "reprendre l'écoute",
        "reprends le micro",
        "active l'écoute",
        "réveille-toi",
        "reveille-toi",
        "réveille toi",
        "reprise",
    ):
        return "resume"
    if low in (
        "arrête l'agent",
        "arrete l'agent",
        "stop agent",
        "stoppe l'agent",
        "quitte l'agent",
        "coupe l'agent",
    ):
        return "stop"
    return None


def _find_recorder_cmd() -> list[str]:
    if shutil.which("parecord"):
        return [
            "parecord",
            "--raw",
            "--format=s16le",
            "--rate=16000",
            "--channels=1",
            "--latency-msec=20",
        ]
    if shutil.which("pw-record"):
        return ["pw-record", "--raw", "--format=s16", "--rate=16000", "--channels=1", "-"]
    if shutil.which("arecord"):
        return ["arecord", "-q", "-t", "raw", "-f", "S16_LE", "-r", "16000", "-c", "1"]
    raise RuntimeError("Aucun outil d'enregistrement micro trouvé (parecord / pw-record / arecord)")


def _read_exact_stream(stream: object, nbytes: int) -> bytes | None:
    chunks: list[bytes] = []
    remaining = nbytes
    while remaining > 0:
        data = stream.read(remaining)  # type: ignore[attr-defined]
        if not data:
            return None
        chunks.append(data)
        remaining -= len(data)
    return b"".join(chunks)
