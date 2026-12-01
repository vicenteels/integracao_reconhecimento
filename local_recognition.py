"""Janela OpenCV local com descritores face-api do cadastro web e liberação da sala."""
import math
import sys
import threading
import time

import cv2

from data import fetch_active_reservations, fetch_web_references, registrar_acesso
from face_api_worker import FaceApiWorker

VERDE = (0, 180, 0)
VERMELHO = (0, 0, 220)
NEGADO = "Acesso facial negado"
# cv2.putText não desenha acentos.
MOTIVOS = {"SEM_RESERVA": "sem reserva neste horario", "OUTRO_PROFESSOR": "reserva de outro professor"}
RESULT_TTL = 2.5


def match_teacher(descriptor, references, threshold=0.6):
    """Retorna (professor, distância) do professor mais próximo abaixo do limiar."""
    if len(descriptor) != 128 or any(not math.isfinite(value) for value in descriptor):
        return None
    best = None
    for teacher in references:
        for reference in teacher["embedding_fotos"]:
            distance = math.sqrt(sum((a - b) ** 2 for a, b in zip(descriptor, reference)))
            if best is None or distance < best[1]:
                best = teacher, distance
    return best if best and best[1] < threshold else None


class ReadyBanner:
    """Controla a exibição única da mensagem 'Pronto' por `duration` segundos."""

    def __init__(self, duration=3.0, clock=time.monotonic):
        self.duration = duration
        self.clock = clock
        self.triggered = False
        self.until = 0.0

    def update(self, is_ready):
        if not self.triggered and is_ready:
            self.triggered = True
            self.until = self.clock() + self.duration
            return True
        return False

    def visible(self):
        return self.triggered and self.clock() < self.until


class WebReferenceCache:
    def __init__(self, database_url, interval=30):
        self.database_url = database_url
        self.interval = interval
        self.references = []
        self.status = "Aguardando sincronização"
        self.initialized = False
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.thread = None

    def refresh(self):
        try:
            refs, invalid = fetch_web_references(self.database_url)
            with self.lock:
                self.references = refs
                self.status = f"Sincronizado: {len(refs)} professor(es); {invalid} referência(s) inválida(s)"
        except RuntimeError:
            with self.lock:
                self.status = "Integração indisponível; usando referências anteriores" if self.references else "Integração indisponível; sem referências"
        finally:
            with self.lock:
                self.initialized = True

    def is_ready(self):
        with self.lock:
            return self.initialized

    def start(self):
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        self.refresh()
        while not self.stop.wait(self.interval):
            self.refresh()

    def close(self):
        self.stop.set()
        if self.thread:
            self.thread.join(timeout=2)


class ReservationMonitor:
    """Monitora reservas vigentes da sala em segundo plano sem bloquear a câmera."""

    def __init__(self, database_url, sala_id, interval=2.0, on_change=None,
                 fetcher=fetch_active_reservations):
        self.database_url = database_url
        self.sala_id = sala_id
        self.interval = interval
        self.on_change = on_change
        self.fetcher = fetcher
        self.reservations = ()
        self.initialized = False
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.thread = None

    def refresh(self):
        changed = False
        try:
            current = tuple(self.fetcher(self.database_url, self.sala_id))
            with self.lock:
                changed = self.initialized and current != self.reservations
                self.reservations = current
                self.initialized = True
        except Exception:
            with self.lock:
                self.initialized = True
        if changed and self.on_change:
            self.on_change()
        return changed

    def snapshot(self):
        with self.lock:
            return self.reservations

    def start(self):
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        self.refresh()
        while not self.stop.wait(self.interval):
            self.refresh()

    def close(self):
        self.stop.set()
        if self.thread:
            self.thread.join(timeout=2)


class FrameSubmitter:
    """Codifica e envia o quadro mais recente ao worker em thread separada."""

    def __init__(self, worker, interval=0.35):
        self.worker = worker
        self.interval = interval
        self._frame = None
        self._stop = False
        self._cond = threading.Condition()
        self._thread = None

    def start(self):
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def push(self, frame):
        with self._cond:
            self._frame = frame
            self._cond.notify()

    def _loop(self):
        last_sent = 0.0
        while True:
            with self._cond:
                while not self._stop and self._frame is None:
                    self._cond.wait(timeout=0.2)
                if self._stop:
                    return
                wait = self.interval - (time.monotonic() - last_sent)
                if wait > 0:
                    self._cond.wait(timeout=wait)
                    if self._stop:
                        return
                frame = self._frame
                self._frame = None
            if frame is None:
                continue
            encoded, jpeg = cv2.imencode(".jpg", frame)
            if encoded:
                self.worker.submit(jpeg.tobytes())
                last_sent = time.monotonic()

    def close(self):
        with self._cond:
            self._stop = True
            self._cond.notify_all()
        if self._thread:
            self._thread.join(timeout=2)


class AccessController:
    """Aplica as regras de reserva sem bloquear a janela da câmera.

    Usa espera maior (`cooldown`) após liberação bem-sucedida e espera curta
    (`denied_cooldown`) após negação, além de permitir reset imediato quando
    uma nova reserva entra no horário.
    """

    def __init__(self, database_url, sala_id, cooldown=15.0, denied_cooldown=3.0,
                 message_seconds=5.0, registrar=registrar_acesso, clock=time.monotonic):
        self.database_url = database_url
        self.sala_id = sala_id
        self.cooldown = cooldown
        self.denied_cooldown = denied_cooldown
        self.message_seconds = message_seconds
        self.registrar = registrar
        self.clock = clock
        self.lock = threading.Lock()
        self.busy = False
        self.next_allowed = {}
        self.message = None  # (texto, cor, expira_em)

    def _show(self, text, color):
        with self.lock:
            self.message = (text, color, self.clock() + self.message_seconds)

    def current_message(self):
        with self.lock:
            if self.message and self.message[2] > self.clock():
                return self.message[:2]
            return None

    def reset_cooldown(self):
        with self.lock:
            self.next_allowed.clear()

    def deny_unknown(self):
        with self.lock:
            busy = self.busy
            showing = self.message and self.message[2] > self.clock()
        if not busy and not showing:
            self._show(NEGADO, VERMELHO)

    def request(self, teacher, background=True):
        now = self.clock()
        with self.lock:
            if self.busy or now < self.next_allowed.get(teacher["id"], -math.inf):
                return False
            self.busy = True
            self.next_allowed[teacher["id"]] = now + self.cooldown
        if background:
            threading.Thread(target=self._run, args=(teacher,), daemon=True).start()
        else:
            self._run(teacher)
        return True

    def _run(self, teacher):
        try:
            allowed, detail = self.registrar(self.database_url, self.sala_id, teacher["id"])
            with self.lock:
                wait = self.cooldown if allowed else self.denied_cooldown
                self.next_allowed[teacher["id"]] = self.clock() + wait
            if not allowed:
                self._show(f"{NEGADO}: {MOTIVOS.get(detail, detail)}", VERMELHO)
            elif detail == "EM_USO":
                self._show(f"Sala liberada para {teacher['nome']}", VERDE)
            else:
                self._show(f"Sala ja liberada para {teacher['nome']}", VERDE)
        except Exception:
            with self.lock:
                # Permite nova tentativa logo em seguida se o banco falhou.
                self.next_allowed.pop(teacher["id"], None)
            self._show("Falha ao consultar reservas; tente novamente", (0, 180, 255))
        finally:
            with self.lock:
                self.busy = False


def _open_camera(camera_index):
    if sys.platform == "win32":
        camera = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        if camera.isOpened():
            return camera
        camera.release()
    camera = cv2.VideoCapture(camera_index)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError(f"Câmera {camera_index} indisponível. Verifique índice e permissões.")
    return camera


def recognize(database_url, sala_id, camera_index=0):
    cache = WebReferenceCache(database_url)
    access = AccessController(database_url, sala_id)
    reevaluate = threading.Event()

    def on_reservations_changed():
        access.reset_cooldown()
        reevaluate.set()

    reservations = ReservationMonitor(database_url, sala_id, interval=2.0, on_change=on_reservations_changed)
    worker = FaceApiWorker()
    submitter = FrameSubmitter(worker, interval=0.35)
    ready_banner = ReadyBanner(duration=3.0)
    camera = None
    try:
        worker.start()
        cache.start()
        reservations.start()
        submitter.start()
        camera = _open_camera(camera_index)
        print("Reconhecimento local iniciado. Pressione q para sair.")
        last_sequence = None
        had_face = False
        while True:
            ok, frame = camera.read()
            if not ok:
                raise RuntimeError("Falha ao ler a câmera.")
            submitter.push(frame)
            display = cv2.flip(frame, 1)
            now = time.monotonic()
            worker_ready, error, result, result_at = worker.snapshot()
            with cache.lock:
                references = cache.references
            if error:
                raise RuntimeError(f"Falha no processamento face-api: {error}")
            if ready_banner.update(worker_ready and cache.is_ready() and result is not None):
                access.reset_cooldown()
                last_sequence = None
            if reevaluate.is_set():
                reevaluate.clear()
                last_sequence = None
            active_result = (
                result if result is not None and result_at is not None and (now - result_at) <= RESULT_TTL
                else None
            )
            if active_result is None:
                if had_face:
                    had_face = False
                    access.reset_cooldown()
            elif references:
                # Decide o acesso uma vez por resultado novo ou após reset de prontidão/reserva.
                new_result = active_result.get("sequence") != last_sequence
                last_sequence = active_result.get("sequence")
                faces = active_result.get("faces", [])
                if not faces:
                    if had_face:
                        had_face = False
                        access.reset_cooldown()
                else:
                    had_face = True
                    known, unknown = [], False
                    frame_width = display.shape[1]
                    for face in faces:
                        box = face.get("box", {})
                        x, y, w, h = (int(box.get(key, 0)) for key in ("x", "y", "width", "height"))
                        found = match_teacher(face.get("descriptor", []), references)
                        if found:
                            known.append(found)
                        else:
                            unknown = True
                        label = found[0]["nome"] if found else "Desconhecido"
                        color = VERDE if found else VERMELHO
                        mirrored_x = frame_width - x - w
                        cv2.rectangle(display, (mirrored_x, y), (mirrored_x + w, y + h), color, 2)
                        cv2.putText(display, label, (max(mirrored_x, 5), max(y - 8, 25)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                    if new_result:
                        if known:
                            access.request(min(known, key=lambda item: item[1])[0])
                        elif unknown:
                            access.deny_unknown()
            if ready_banner.visible():
                width = display.shape[1]
                cv2.rectangle(display, (0, 0), (width, 40), VERDE, -1)
                text = "Pronto"
                (text_w, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
                cv2.putText(display, text, (max((width - text_w) // 2, 10), 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            message = access.current_message()
            if message:
                text, color = message
                height = display.shape[0]
                cv2.rectangle(display, (0, height - 40), (display.shape[1], height), color, -1)
                cv2.putText(display, text[:70], (10, height - 13), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            cv2.imshow("Reconhecimento facial", display)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        submitter.close()
        reservations.close()
        cache.close()
        worker.close()
        if camera:
            camera.release()
        cv2.destroyAllWindows()
