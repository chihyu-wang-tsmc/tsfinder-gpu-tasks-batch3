"""很多張顯示卡一起算：每張卡一個 worker，自己從清單領下一個還沒人做的工作，做完再領。

不需要排程軟體。領工作靠 out/locks/ 裡的檔案，所以只要看得到同一個 out/，幾張卡、幾台機器一起算都可以，隨時可以多加，
也隨時可以停。停掉的工作沒有人碰以後會自動空出來。
"""
import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

BEAT, LOST = 30, 600                            # s between two signs of life; without one for so long, a job is free again
PAUSE = 15                                      # s before looking again when others have all the jobs
CHANCES = 2                                     # times a job may go wrong before the others go on without it


def save(path, q):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f"{path.name}.{socket.gethostname()}.{os.getpid()}.part")     # never a half-written file
    part.write_text(json.dumps(q, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(part, path)


def read(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}


def clean(exc):
    """The error in one line, without the paths of this machine: it is shown on the screen that is passed on."""
    return re.sub(r"[^\s'\"]*[/\\][^\s'\"]*", "…", " ".join(f"{type(exc).__name__}: {exc}".split()))[:200]


def no_memory(exc):
    return isinstance(exc, MemoryError) or bool(re.search(
        r"out ?of ?memory|not enough .*memory|insufficient .*memory|memory ?allocation", f"{type(exc).__name__}: {exc}".lower()))


# --- who does what ---------------------------------------------------------------------------------

class Claim:
    """The right to do one job: a file that only one worker can create. A thread touches it as long as the job runs."""

    def __init__(self, path):
        self.path, self.over = Path(path), threading.Event()

    @staticmethod
    def me():
        """This process. Containers can have the same name and count their processes each for itself."""
        try:
            space = os.readlink("/proc/self/ns/pid")
        except OSError:
            space = ""
        return dict(host=socket.gethostname() + space, pid=os.getpid())

    def take(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        for _ in range(2):
            try:
                with open(self.path, "x", encoding="utf-8") as f:
                    json.dump(self.me(), f)
            except FileExistsError:
                if self.held():
                    return False
                self.path.unlink(missing_ok=True)       # whoever had it is gone
                continue
            threading.Thread(target=self._beat, daemon=True).start()
            return True
        return False

    def _beat(self):
        while not self.over.wait(BEAT):
            try:
                os.utime(self.path)
            except OSError:
                pass

    def held(self):
        """Is somebody at work on it? The time is asked from the disk, because the clocks of two machines can differ."""
        try:
            who, touched = read(self.path), self.path.stat().st_mtime
        except (OSError, ValueError):                   # just gone, or just being written
            return self.path.exists()
        if who.get("host") == self.me()["host"]:
            try:
                os.kill(who["pid"], 0)
            except ProcessLookupError:
                return False
            except (OSError, KeyError):
                pass
        now = self.path.with_name(f".now.{socket.gethostname()}.{os.getpid()}")
        now.write_text("")
        age = now.stat().st_mtime - touched
        now.unlink(missing_ok=True)
        return age < LOST

    def __enter__(self):
        return self

    def __exit__(self, *error):
        self.over.set()
        self.path.unlink(missing_ok=True)


class Job:
    """One piece of work. `run(note)` returns what goes to `path`; a job is done when that file is there."""

    def __init__(self, name, path, run, after=(), gb=0):
        self.name, self.path, self.run, self.after, self.gb = name, path, run, after, gb

    @property
    def done(self):
        return self.path.exists()


class Worker:
    """Takes one job after the other from plan(over), a list that is made anew each time from what is on the disk, the most
    urgent job first. `over(job)` tells the plan whether a job is done or given up. When there is no job left but others
    are still at work, it calls spare(say), which does some work for them if there is any and says whether it did."""

    def __init__(self, out, step, plan, gb=0, spare=None, tidy=None):
        self.out, self.step_name, self.plan, self.gb, self.spare, self.tidy = out, step, plan, gb, spare, tidy
        self.began, self.too_big, self.card = time.time(), set(), os.environ.get("BATCH3_CARD")

    def say(self, text):
        print(f"{time.strftime('%m-%d %H:%M')} {f'[卡 {self.card}] ' if self.card else ''}{text}", flush=True)

    def trouble(self, job):
        """Where the last error of this job is; the file goes when the job succeeds."""
        return self.out / "failed" / self.step_name / f"{job.name}.json"

    def given_up(self, job):
        q = read(self.trouble(job))
        return q.get("count", 0) >= CHANCES and q["time"] > self.began

    def over(self, job):
        return job.done or self.given_up(job)

    def step(self):
        """Do one job. True if there was one, None if others are at work on what is left, False if nothing is left."""
        busy = False
        for job in self.plan(self.over):
            if self.over(job) or not all(self.over(before) for before in job.after):
                continue
            if job.gb > self.gb:
                self.too_big.add(job.name)
                continue
            claim = Claim(self.out / "locks" / self.step_name / f"{job.name}.lock")
            if not claim.take():
                busy = True
                continue
            with claim:
                if not job.done:                # it may have been finished since the list was made
                    self.attempt(job)
            return True
        return None if busy else False

    def attempt(self, job):
        log, began = self.out / "log" / self.step_name / f"{job.name}.txt", time.time()
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "a", encoding="utf-8") as file:
            def note(text):
                print(f"{time.strftime('%m-%d %H:%M:%S')} {text}", file=file, flush=True)

            self.say(f"{job.name} 開始")
            note(f"=== {job.name} 開始 ===")
            try:
                q = job.run(note)
                save(job.path, dict(q, minutes=round((time.time() - began) / 60, 1)))
                self.trouble(job).unlink(missing_ok=True)
                self.say(f"{job.name} 完成，{(time.time() - began) / 60:.0f} 分鐘" + (f"。{q['said']}" if q.get("said") else ""))
            except Exception as exc:            # it does not stop the others, and what was computed stays stored
                note(traceback.format_exc())
                before = read(self.trouble(job))
                count = before["count"] + 1 if before and before["time"] > self.began else 1
                save(self.trouble(job), dict(error=clean(exc), count=count, time=time.time()))
                self.say(f"{job.name} 中途出錯：{clean(exc)}" + ("。顯示卡記憶體不夠" if no_memory(exc) else "")
                         + ("，等一下再試一次" if count < CHANCES else "，先跳過"))
        if self.tidy:
            self.tidy()

    def run(self):
        """Until there is nothing left to do, for this card or for the others. The number of jobs that were given up."""
        told = False
        while (did := self.step()) is not False:
            if did or self.spare and self.spare(self.say):
                told = False
                continue
            if not told:
                self.say("手上沒有可以領的工作，等別張卡算完")
            told = True
            time.sleep(PAUSE)
        if self.too_big:
            self.say(f"這張卡只有 {self.gb:.0f} GB，有 {len(self.too_big)} 個工作要記憶體大一點的卡：{'、'.join(sorted(self.too_big))}")
        return sum(self.given_up(job) for job in self.plan(self.over))


# --- one worker for every card ------------------------------------------------------------------------

def cards(wanted=None):
    """What CUDA_VISIBLE_DEVICES has to be for each card that may be used: those named, those that a queueing system has
    given to this process, or all of this machine. A card that is cut into slices (MIG) counts as its slices."""
    allowed = wanted or os.environ.get("CUDA_VISIBLE_DEVICES")
    if allowed:
        return [name.strip() for name in allowed.split(",") if name.strip()]
    try:
        listed = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    found = []
    for line in listed.splitlines():
        if whole := re.match(r"GPU (\d+):", line):
            found.append([whole[1]])
        elif found and (part := re.search(r"UUID:\s*(MIG-[^)\s]+)", line)):
            found[-1].append(part[1])
    return [name for card in found for name in card[1:] or card]


def launch(arguments, which):
    """This program once more for every card, until all of them are through."""
    try:
        cores = len(os.sched_getaffinity(0))
    except AttributeError:
        cores = os.cpu_count() or 8
    children = []
    for card in which:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=card, BATCH3_CARD=card if len(card) < 12 else card[:12])
        for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            env.setdefault(key, str(max(1, min(16, cores // len(which)))))
        children.append(subprocess.Popen([sys.executable, *arguments, "--one"], env=env))

    def stop(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)         # a queueing system that ends this program means its workers as well
    try:
        for child in children:
            child.wait()
    except KeyboardInterrupt:
        for child in children:
            if child.poll() is None:
                child.send_signal(signal.SIGINT)
        for child in children:
            child.wait()
        raise
