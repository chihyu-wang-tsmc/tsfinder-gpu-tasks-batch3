"""用 DFT 精修 AI 模型找到的過渡態，並確認它接到反應物和產物。設定是 tsfind.surfaces.REFERENCE_LEVEL，和 tsfind certify 相同。

每個反應的工作：

  ts1…       從模型的結構和曲率出發，只用受力走到山口。
  ts1.exact  在那裡算真正的曲率，數虛頻。多出來的方向推開再精修，最多三輪。也看電子不成對會不會比較低。
  ts1.side1、ts1.side2   沿反應的方向往兩邊各推 0.30 Å，再放鬆，到看得出是反應物還是產物為止。
  large1…、complex1…     分開的大反應物，和靠在一起的兩個反應物，用同樣的標準放鬆。能障從它們算起。

只有能量最低的山口（和差不到 CHECK_BAND 的）才算曲率和兩側。最低的不通過，就換下一個。

每次受力和曲率都存在 out/dft/store/，算過的不會重算。
"""
import hashlib
import json
import os
import threading
import time
from functools import cached_property

import numpy as np

from jobs import Claim, Job, clean, no_memory, read, save
from on_model import Search
from reactions import known, start
from saddle import CAREFUL, EV, SETTLED, SIDE_STEP, landing, largest_force, lengths, refine, said, settle, tighten, verdict

SAME_ENERGY = 0.002                             # eV; further from our numbers, something is different
CHECK_BAND = 0.05                               # eV above the lowest pass, there it gets a curvature and both sides as well
ARRIVE, SIDE_STEPS = 0.002, 200                 # Ha/A, where a side already is one of the two ends; steps
SHIFT = 0.01                                    # A, for the curvature from forces
NEEDS = dict(rxn7=38, rxn6=70, rxn5=70)         # GB of a card


# --- DFT, remembered on disk ---------------------------------------------------------------------------

class Raw:
    """tsfinder's own DFT for one molecule, at the level that it certifies with."""

    def __init__(self, symbols):
        from tsfind.surfaces import make_surface

        self.pes = make_surface("dft", symbols)

    def both(self, x, near=None, density=False):
        """(energy in Ha, gradient in Ha/A), and the density if asked for. `near` is the density of a structure next to it:
        tsfinder starts from that one for the small shifts of a curvature."""
        from atomistic_foundation.saddle.dft_pes import _ANGSTROM_PER_BOHR
        from ts_finder.method.gradient import energy_and_gradient

        let_go()                                # the integrals of a large molecule fill half of the card; one set at a time
        e, g, *more = energy_and_gradient(self.pes._species(x), self.pes.cfg, self.pes.backend, dm0=near, return_dm=density)
        return float(e), np.asarray(g, float).reshape(-1) / _ANGSTROM_PER_BOHR, *more

    def hessian(self, x):
        let_go()
        return np.asarray(self.pes.hessian(x), float)

    def open_shell(self, x):
        """Would the energy fall if the two electrons of a pair did not have to share an orbital? The highest pair is
        split between both sides to begin with; if it closes again, nothing was gained."""
        from dataclasses import replace

        import cupy
        from ts_finder.method.gradient import _converged_mf
        from ts_finder.method.robustness import build_ladder

        species, cfg, backend = self.pes._species(x), self.pes.cfg, self.pes.backend
        let_go()
        mf = _converged_mf(species, cfg, backend)
        C, e, full, closed = cupy.asarray(mf.mo_coeff), cupy.asarray(mf.mo_energy), cupy.asarray(mf.mo_occ) > 0, float(mf.e_tot)
        del mf
        let_go()
        homo = int(cupy.where(full, e, -cupy.inf).argmax())
        lumo = int(cupy.where(full, cupy.inf, e).argmin())
        spins = []
        for sign in (1, -1):
            c = C[:, full & (cupy.arange(len(e)) != homo)]
            c = cupy.concatenate([c, ((C[:, homo] + sign * C[:, lumo]) / 2 ** 0.5)[:, None]], axis=1)
            spins.append(c @ c.T)
        free = backend._attempt_mf(species, replace(cfg, uks=True), build_ladder(cfg.robustness)[0], dm0=cupy.stack(spins))
        return dict(closed=closed, open=float(free.e_tot), s2=float(free.spin_square()[0]), converged=bool(free.converged))


def let_go():
    """Give back the memory of the card that is no longer used."""
    import gc

    gc.collect()
    try:
        import cupy

        cupy.get_default_memory_pool().free_all_blocks()
        cupy.get_default_pinned_memory_pool().free_all_blocks()
    except ImportError:
        pass


def card():
    """(GB in all, GB free, name) of the card that this process uses."""
    import cupy

    free, total = cupy.cuda.runtime.memGetInfo()
    return total / 1024 ** 3, free / 1024 ** 3, cupy.cuda.runtime.getDeviceProperties(0)["name"].decode()


class CardMemory:
    """The most memory in use on this card, in GB, while the block runs. It is looked up five times a second."""

    def __enter__(self):
        self.most, self.over = 0.0, threading.Event()
        self.thread = threading.Thread(target=self._watch, daemon=True)
        self.thread.start()
        return self

    def _watch(self):
        try:
            while not self.over.wait(0.2):
                total, free, _ = card()
                self.most = max(self.most, total - free)
        except Exception:                       # only a number for planning, never a reason to stop
            pass

    def __exit__(self, *error):
        self.over.set()
        self.thread.join()


class Surface:
    """DFT for one molecule. Every result goes to disk and is read back when the same structure is asked for again."""

    costly = True                               # saddle.tighten() then asks for few curvatures

    def __init__(self, symbols, out, name, split=False):
        from tsfind.surfaces import REFERENCE_LEVEL

        self.symbols, self.out, self.split = list(symbols), out, split
        self.salt = (json.dumps(REFERENCE_LEVEL, sort_keys=True) + " ".join(symbols)).encode()
        self.folder, self.seen, self.note = out / "dft" / "store" / name, {}, print
        self.folder.mkdir(parents=True, exist_ok=True)
        self.count = dict(gradients=0, gradient_s=0.0, hessians=0, hessian_s=0.0, hessian_GB=0.0, reused=0)

    @cached_property
    def raw(self):                              # only when something has to be computed
        return Raw(self.symbols)

    def _path(self, kind, x):
        same = (np.round(x, 9) + 0.0).tobytes()                     # + 0.0 drops -0
        return self.folder / f"{kind}_{hashlib.sha1(self.salt + same).hexdigest()[:20]}.npz"

    def known(self, kind, x):
        """What is stored for this structure. One that differs in the last digits only counts as well: another kind of
        CPU rounds differently, and a run that was stopped has to find its own steps again."""
        path = self._path(kind, x)
        if path.exists():
            return np.load(path)
        for path in self.folder.glob(f"{kind}_*.npz"):
            if path not in self.seen and ".part" not in path.name:
                self.seen[path] = np.load(path)["x"]
        return next((np.load(path) for path, y in self.seen.items() if path.name.startswith(kind) and np.abs(x - y).max() < 1e-6), None)

    def _stored(self, kind, x, compute):
        x = np.asarray(x, float).reshape(-1)
        q = self.known(kind, x)
        if q is not None:
            self.count["reused"] += 1
            return q
        began, q = time.time(), compute(x)
        self.count[f"{kind}s"] += 1
        self.count[f"{kind}_s"] += time.time() - began
        write(self._path(kind, x), x=x, seconds=time.time() - began, **q)
        return q

    def both(self, x):
        """(energy in Ha, gradient in Ha/A)"""
        q = self._stored("gradient", x, lambda x: dict(zip("eg", self.raw.both(x))))
        return float(q["e"]), np.asarray(q["g"])

    def many(self, xs):
        return [self.both(x) for x in xs]

    def hessian(self, x):
        return np.asarray(self._stored("hessian", x, self._hessian)["H"])

    def _hessian(self, x):
        why, began = "照 --split 的要求", time.time()
        if not self.split:
            self.note("  算曲率…")
            try:
                with CardMemory() as most:
                    H = self.raw.hessian(x)
                self.count["hessian_GB"] = max(self.count["hessian_GB"], round(most.most, 1))
                self.note(f"  曲率算完，{(time.time() - began) / 60:.0f} 分鐘，顯示卡最多用了 {most.most:.0f} GB")
                return dict(H=H, how="analytic")
            except Exception as exc:            # not enough memory, or the result breaks a rule that must hold
                why = "顯示卡記憶體不夠" if no_memory(exc) else f"解析的曲率算不出來（{clean(exc)}）"
        let_go()                                # only here, where what the failed attempt held has been let go
        self.note(f"  {why}，改用 {2 * len(x)} 次受力的差，別張卡閒著就會來幫忙")
        H = self._from_forces(x)
        self.note(f"  曲率算完，{(time.time() - began) / 60:.0f} 分鐘")
        return dict(H=H, how="forces")

    def _from_forces(self, x):
        """The curvature from the forces at 0.01 A to either side. Every card that has nothing else to do helps, see help_out()."""
        key = self._path("around", x).stem
        folder, asked = self.folder / key, self.out / "dft" / "asked" / f"{key}.json"
        if not (folder / "centre.npz").exists():
            e, g, density = self.raw.both(x, density=True)
            write(folder / "centre.npz", x=x, density=density)
        save(asked, dict(name=self.folder.name, symbols=self.symbols, n=2 * len(x)))
        while todo := missing(folder, 2 * len(x)):
            if not one_shift(self.raw, folder, todo, self.out):
                time.sleep(2)                   # the last ones are being worked on elsewhere
        g = np.array([np.load(folder / f"{j}.npz")["g"] for j in range(2 * len(x))])
        asked.unlink(missing_ok=True)
        rows = (g[::2] - g[1::2]) / (2 * SHIFT)
        return (rows + rows.T) / 2


def write(path, **q):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f"{path.stem}.{os.getpid()}.part.npz")    # never a half-written file
    np.savez(part, **q)
    os.replace(part, path)


def missing(folder, n):
    there = {path.stem for path in folder.glob("*.npz")}
    return [j for j in range(n) if str(j) not in there]


def one_shift(raw, folder, todo, out):
    """The forces at one shifted structure that nobody is working on. False if there is none."""
    first = int(np.random.default_rng().integers(len(todo)))
    for j in todo[first:] + todo[:first]:
        claim = Claim(out / "locks" / f"{folder.name}.{j}.lock")
        if not claim.take():
            continue
        with claim:
            if not (folder / f"{j}.npz").exists():
                centre = np.load(folder / "centre.npz")
                x = centre["x"].copy()
                x[j // 2] += SHIFT if j % 2 == 0 else -SHIFT
                write(folder / f"{j}.npz", g=raw.both(x, near=centre["density"])[1])
        return True
    return False


class Helper:
    """What a card does when no job is left for it: forces for a curvature that another card has asked for."""

    def __init__(self, out, gb):
        self.out, self.gb, self.raw, self.helped, self.off = out, gb, {}, set(), False

    def __call__(self, say):
        for path in sorted((self.out / "dft" / "asked").glob("*.json")) if not self.off else ():
            q = read(path)
            if not q or NEEDS[q["name"].split("_")[0]] > self.gb:
                continue
            folder = self.out / "dft" / "store" / q["name"] / path.stem
            todo = missing(folder, q["n"])
            if q["name"] not in self.raw:
                self.raw = {q["name"]: Raw(q["symbols"])}
                let_go()
            try:
                if todo and one_shift(self.raw[q["name"]], folder, todo, self.out):
                    if path.stem not in self.helped:
                        say(f"來幫忙算 {q['name']} 的曲率，還有 {len(todo)} 次受力")
                        self.helped.add(path.stem)
                    return True
            except Exception as exc:            # the one who asked will see it as well, if it is no fault of this card
                say(f"幫忙時出錯，這張卡不再幫忙：{clean(exc)}")
                self.off = True
        return False


# --- the jobs ---------------------------------------------------------------------------------------------

def check(out, note):
    """Is it the same DFT as ours? Two energies that we know, and the silanol, which is relaxed already."""
    q = {}
    for name, ours in known()["dft"].items():
        symbols, x, _ = start(name)
        e, g = Surface(symbols, out, name.split("_")[0]).both(x)
        q[name] = dict(e=e, fmax=largest_force(g), off=(e - ours) * EV)
        note(f"  {name}：{e:.8f} Ha，和我們的差 {q[name]['off'] * 1000:.3f} meV，受力 {q[name]['fmax']:.5f}")
        if abs(q[name]["off"]) > SAME_ENERGY:
            raise ValueError(f"DFT 和我們的不同：{name} 是 {e:.6f}，應該是 {ours:.6f} Ha")
    return dict(q, said="DFT 和我們的相符，最多差 " + f"{max(abs(p['off']) for p in q.values()) * 1000:.3f} meV")


class Certify:
    """One reaction with DFT: its jobs, and what they have found so far, one file for each in `folder`."""

    def __init__(self, out, short, split=False):
        self.out, self.short, self.split, self.folder = out, short, split, out / "dft" / short
        self.model = Search(out, short, None)
        self.rx, self.surfaces, self.picked = self.model.rx, {}, self.model.found("pick")

    def molecule(self, kind):
        return dict(ts=self.rx, large=self.model.alone, complex=self.model.apart)[kind]

    def pes(self, kind, note):
        name = f"{self.short}_large" if kind == "large" else self.short
        if name not in self.surfaces:
            self.surfaces[name] = Surface(self.molecule(kind).symbols, self.out, name, self.split)
        self.surfaces[name].note = note
        self.surfaces[name].count.update(gradients=0, gradient_s=0.0, hessians=0, hessian_s=0.0, reused=0)
        return self.surfaces[name]

    def right(self, kind, x):
        """Is a reactant still the reactant that it was? A transition state has its two sides to tell."""
        return kind == "ts" or bool(dict(large=self.model.right_alone, complex=self.model.right_complex)[kind](x))

    def found(self, name):
        return read(self.folder / f"{name}.json")

    def job(self, name, run, after=()):
        return Job(f"{self.short}.{name}", self.folder / f"{name}.json", run, after, NEEDS[self.short])

    # What each job does ...

    def forces(self, kind, k, note):
        """From the structure and the curvature of the model to where DFT has the pass or the minimum, on the forces alone."""
        p, pes, rx = self.picked[kind][k - 1], self.pes(kind, note), self.molecule(kind)
        x, mode, steps, settled = tighten(pes, rx, np.array(p["x"]), kind == "ts", note, exact=False,
                                          follow=np.array(p["mode"]) if kind == "ts" else None, H=self.model.hessian(p["hessian"]))
        e, g = pes.both(x)
        return self.done(pes, dict(x=x.tolist(), mode=None if mode is None else mode.tolist(), e=e, fmax=largest_force(g), steps=steps,
                                   settled=settled, lengths=lengths(self.rx, x) if kind != "large" else None, right=self.right(kind, x)),
                         f"{e:.6f} Ha，受力 {largest_force(g):.5f}，{steps} 步" + ("" if settled else "，還沒停穩"))

    def exact(self, kind, k, note):
        """The curvature there, how many ways lead down, and once more from the ones that should not."""
        p, pes, rx = self.found(f"{kind}{k}"), self.pes(kind, note), self.molecule(kind)
        x, follow = np.array(p["x"]), np.array(p["mode"]) if kind == "ts" else None
        q = refine(pes, rx, x, note, climbing=kind == "ts", follow=follow)
        q["right"] = self.right(kind, q["x"])
        if kind != "large":
            q["lengths"] = lengths(self.rx, q["x"])
        if kind == "ts":
            try:
                q["open"] = pes.raw.open_shell(np.array(q["x"]))
                note(f"  電子不成對：低 {(q['open']['closed'] - q['open']['open']) * EV:.3f} eV，<S²> {q['open']['s2']:.2f}")
            except Exception as exc:            # a remark on the result, not a part of it
                q["open"] = dict(error=clean(exc))
                note(f"  電子不成對的檢查沒算成：{clean(exc)}")
        return self.done(pes, q, f"{q['e']:.6f} Ha，虛頻 {q['n_negative']} 個，最低 {q['cm'][0]:.0f} cm-1" + ("" if q["settled"] else "，還沒停穩"))

    def side(self, k, sign, note):
        """0.30 A to one side of the pass along its imaginary mode, then down until it is one of the two ends, or settles."""
        q, pes, rx = self.found(f"ts{k}.exact"), self.pes("ts", note), self.rx
        x, v, e_pass = np.array(q["x"]), np.array(q["mode"]), q["e"]

        def arrived(y, e, force):
            note(f"    {(e - e_pass) * EV:+.3f} eV，受力 {force:.5f}")
            return force < ARRIVE and e < e_pass and landing(rx, y)["how"] in ("same", "swapped")

        d = settle(pes, rx, [x + sign * SIDE_STEP / largest_force(v) * v], SETTLED, SIDE_STEPS, longest=CAREFUL, enough=arrived)[0]
        where = landing(rx, d.x)
        s = dict(where, x=d.x.tolist(), e=d.e, eV=(d.e - e_pass) * EV, fmax=d.force, steps=d.steps, lengths=lengths(rx, d.x),
                 settled=bool(d.e < e_pass and (d.force < SETTLED or arrived(d.x, d.e, d.force))), isomer=rx.isomer(d.x))
        return self.done(pes, s, f"{said(s)}，比山口低 {-s['eV']:.2f} eV，{d.steps} 步")

    @staticmethod
    def done(pes, q, text):
        return dict(q, cost=dict(pes.count), said=text)

    # ... what follows from it ...

    def state(self, k):
        """(pass, fail, unclear, open or higher; why) of the transition state k, by rules that were set before anything was
        computed. Open: something has still to be computed. Unclear: everything is, and it does not say either way.
        Higher: a lower one has passed, so this one is not looked at any further."""
        q, sides = self.found(f"ts{k}.exact"), [self.found(f"ts{k}.side{i}") for i in (1, 2)]
        if not q:
            higher = self.energy("ts", k) is not None and any(
                self.found(f"ts{j}.exact") and self.energy("ts", j) + CHECK_BAND / EV < self.energy("ts", k) and self.state(j)[0] == "pass"
                for j in self.order("ts") if j != k)
            return ("higher", "") if higher else ("open", "還沒數虛頻")
        if not q["settled"]:
            return "unclear", "沒停穩"
        if q["n_negative"] != 1:
            return "fail", f"{q['n_negative']} 個虛頻" + (f"，第二個 {q['cm'][1]:.0f}" if q["n_negative"] > 1 else "")
        if not all(sides):
            return "open", "兩側還沒算完"
        found = verdict(sides)
        if found == "open":
            return "unclear", "有一側沒停穩"
        if found != "yes":
            return "fail", "兩側是同一個" if found == "no" else "有一側是別的東西"
        if next(s for s in sides if s["end"] == "reactant")["isomer"] != self.model.isomer:
            return "fail", "是另一個異構物"
        return "pass", ""

    def passes(self):
        """The numbers of the transition states that are on the list: those that the models put first, and two more each time
        all of them have turned out to be no good."""
        n, there = self.picked["first"], len(self.picked["ts"])
        while n < there and all(self.state(k)[0] in ("fail", "unclear") for k in range(1, n + 1)):
            n = min(n + 2, there)
        return range(1, n + 1)

    def energy(self, kind, k):
        """The lowest that is known for this one, or None; also None for a reactant that has turned into something else."""
        q = self.found(f"{kind}{k}.exact") or self.found(f"{kind}{k}")
        return q.get("e") if q.get("right", True) else None

    def order(self, kind):
        """The numbers of those that have an energy, the lowest first."""
        e = {k: self.energy(kind, k) for k in range(1, len(self.picked[kind]) + 1)}
        return sorted((k for k in e if e[k] is not None), key=e.get)

    # ... and in which order.

    def plan(self, over):
        """The jobs that can be named by now, in groups, the most urgent first."""
        self.picked = self.picked or self.model.found("pick")
        if not self.picked:
            return []
        rough = {kind: [self.job(f"{kind}{k}", lambda note, kind=kind, k=k: self.forces(kind, k, note)) for k in those]
                 for kind, those in dict(ts=self.passes(), **{kind: range(1, len(self.picked[kind]) + 1) for kind in ("large", "complex")}).items()}
        checks, sides, last = [], [], []
        alive = [k for k in self.order("ts") if self.state(k)[0] in ("pass", "open")]
        for k in alive:
            if (self.energy("ts", k) - self.energy("ts", alive[0])) * EV > CHECK_BAND:
                break
            checks.append(self.job(f"ts{k}.exact", lambda note, k=k: self.exact("ts", k, note)))
            q = self.found(f"ts{k}.exact")
            if q and q["settled"] and q["n_negative"] == 1:
                sides += [self.job(f"ts{k}.side{i}", lambda note, k=k, sign=sign: self.side(k, sign, note)) for i, sign in ((1, 1), (2, -1))]
        for kind in ("large", "complex"):
            if self.order(kind) and all(map(over, rough[kind])):
                k = self.order(kind)[0]
                last.append(self.job(f"{kind}{k}.exact", lambda note, kind=kind, k=k: self.exact(kind, k, note)))
        return [sides, checks, rough["ts"], rough["large"], rough["complex"], last]
