"""用 AI 模型（eSEN 和 UMA）找過渡態，不做 DFT。每個工作是一個函數，回傳的東西由 jobs.py 存成一個檔案。

每個反應依序是：

  large     大的反應物分子單獨一個，找最低的構形。
  draw      只看反應式，隨機畫出整個山口，把會變的四根鍵固定在 PATTERNS 的長度，放鬆，再隨機轉動能轉的鍵。
  pass      從上面每一個最低的結構出發：爬到真正的山口、數虛頻、往兩側滑下去看接到哪裡。
  near      在最好的山口附近再找，沒有更低的就停，最多六輪。
  uma       最低的幾個山口用 UMA 再精修一次。兩個模型的看法不同時，兩邊認為低的都交給 DFT。
  complex   兩個反應物靠在一起，找最低的構形。
  pick      挑出要交給 DFT 的結構。
"""
import time
from functools import lru_cache
from itertools import combinations

import numpy as np

from jobs import Job, no_memory, read
from reactions import BONDED, RADIUS, Molecule, Reaction, bonded, kinds, known, neighbours, start
from saddle import CAREFUL, EV, KCAL, SAME, SIDE_STEP, apart, landing, largest_force, lengths, refine, said, settle, verdict, view

MODELS = {"esen": "eSEN", "uma": "UMA"}
SAME_KCAL = 0.05                                # further from our numbers for the small example: something differs
# How long the four bonds that change are held in a guess, as multiples of the summed covalent radii. In rxn5 and rxn6
# the first one is the only candidate that the project has for rxn6, the hydrogen already on the nitrogen; the others have
# it move together with the heavy atoms or after them. The certified transition states of rxn1 to rxn4 are of these kinds.
# In rxn7 the first one is the project's certified transition state.
PATTERNS = dict(
    #      N11-H39 O14-H45 N11-O14 H39-H45
    rxn7=((1.97, 1.53, 1.69, 1.37), (1.53, 1.97, 1.69, 1.37), (1.60, 1.60, 1.50, 1.50), (1.35, 1.35, 1.35, 1.60)),
    #       N2-Si7  O8-H66  N2-H66  Si7-O8
    rxn6=((1.06, 1.62, 1.03, 1.27), (1.05, 1.35, 1.17, 1.18), (1.17, 1.17, 1.17, 1.17), (1.10, 1.25, 1.22, 1.05),
          (1.22, 1.10, 1.45, 1.00)),
    #      Si9-N27 O11-H75 Si9-O11 N27-H75
    rxn5=((1.06, 1.62, 1.27, 1.03), (1.05, 1.35, 1.18, 1.17), (1.17, 1.17, 1.17, 1.17), (1.10, 1.25, 1.05, 1.22),
          (1.22, 1.10, 1.00, 1.45)))
SHARES, REACTANT_SHARES = 2, 4                  # jobs for every pattern, and for a reactant, each with other random numbers
SIZE = dict(drawings=80, near_drawings=40, conformers=100, rounds=16, calm=3, kicks=32, base=16, keep=4, near_keep=6, uma=8, nears=6)
WINDOW, NEAR_WINDOW = 0.25, 0.10                # eV above the lowest one of a job that is still worth a look
PATIENCE = 600                                  # s for the drawings of one job; the cage of rxn6 can take 2 s for one
ROUGH, CLOSE, SIDE = (0.010, 80), (0.003, 150), (0.0005, 800)     # force in Ha/A and steps: all, the lowest, to the end
PUSHED = tuple(round(0.1 * k, 1) for k in range(-6, 7))     # A, how far the four bonds are pushed in crest()
ARRIVE = 0.002                                  # Ha/A, where a side already is one of the two ends
SHARPEST, ROOM = 65, 0.20                       # degrees between two bonds of an atom that reacts; A beyond a bond
SAME_START = 0.03                               # A in apart(); two starts this close need not both be followed
TOO_HIGH = 0.50                                 # eV above the best pass, there the sides are not worth it
LOWER = 0.005                                   # eV that a round has to gain for another one
OTHER_KIND = 0.15                               # A; with a changing bond that much longer or shorter, a pass is of another kind
BAND, MOST_DFT, SPARE = 0.08, 4, 4              # eV above the lowest pass and number of passes for DFT; more if all of those fail


# --- the models -----------------------------------------------------------------------------------

@lru_cache(None)
def prepare():
    """Let every surface that tsfind makes share one copy of the model instead of reading it again."""
    from fairchem.core import pretrained_mlip

    pretrained_mlip.get_predict_unit = lru_cache(None)(pretrained_mlip.get_predict_unit)


class Model:
    """One of tsfind's learned surfaces for one molecule. It remembers the last structure it was asked about."""

    group = 32                                  # how many structures it takes at once

    def __init__(self, key, symbols, device):
        from tsfind.surfaces import make_surface

        prepare()
        self.symbols = list(symbols)
        self.raw, self.at, self.curved_at = make_surface(key, symbols, device=device), None, None

    def both(self, x):
        """(energy in Ha, gradient in Ha/A)"""
        if self.at is None or not np.array_equal(self.at, x):
            self.value = float(self.raw.energy(x)), np.asarray(self.raw.gradient(x), float).reshape(-1)
            self.at = np.array(x, float)
        return self.value

    def batch(self, xs):
        """both() of several structures in one go: on a graphics card that is hardly slower than a single one."""
        from ase import Atoms
        from fairchem.core.datasets.atomic_data import atomicdata_list_to_batch

        calc = self.raw.calc
        q = calc.predictor.predict(atomicdata_list_to_batch([calc.a2g(Atoms(
            self.symbols, np.reshape(x, (-1, 3)), info=dict(charge=0, spin=1))) for x in xs]))
        e, f = (q[key].detach().cpu().numpy().astype(float) for key in ("energy", "forces"))
        return list(zip((e.reshape(-1) / EV).tolist(), -f.reshape(len(xs), -1) / EV))

    def many(self, xs):
        """both() of any number of structures, in groups that fit the card."""
        size = Model.group                      # it can shrink on the way
        if len(xs) > size:
            return [y for k in range(0, len(xs), size) for y in self.many(xs[k:k + size])]
        if len(xs) < 2:
            return [self.both(x) for x in xs]
        try:
            return self.batch(xs)
        except Exception as exc:
            if not no_memory(exc):
                raise
        free_memory()                           # only here, where what the failed attempt held has been let go
        Model.group = len(xs) // 2
        return self.many(xs)

    def hessian(self, x, h=0.01):
        """The curvature in Ha/A^2, from the gradients at 0.01 A to either side along every coordinate."""
        if self.curved_at is None or not np.array_equal(self.curved_at, x):
            steps = h * np.eye(len(x))
            ahead, behind = np.split(np.array([g for _, g in self.many([*(x + steps), *(x - steps)])]), 2)
            rows = (ahead - behind) / (2 * h)
            self.curved, self.curved_at = (rows + rows.T) / 2, np.array(x, float)
        return self.curved


def free_memory():
    import gc

    import torch

    gc.collect()
    torch.cuda.empty_cache()


# --- down to the bottom ------------------------------------------------------------------------------------

def bottom(pes, rx, x, note):
    """The minimum below x: most of the way with settle(), which is quick, the end and the curvature with refine()."""
    return refine(pes, rx, settle(pes, rx, [x], *SIDE)[0].x, note, climbing=False)


# --- random structures ------------------------------------------------------------------------------------

def intact(rx, x):
    """Is every bond as it should be, apart from those between the atoms that react?"""
    react = {int(i) + 1 for i in rx.changing.reshape(-1)}
    return not any(not pair <= react for pair in rx.bonded(x) ^ rx.all_bonds)


def crowded(rx, x):
    """Are two atoms that have nothing to do with each other almost as close as in a bond?"""
    p, r = np.reshape(x, (-1, 3)), np.array([RADIUS[s] for s in rx.symbols])
    d = np.linalg.norm(p[:, None] - p[None], axis=-1) - BONDED * (r[:, None] + r[None])
    d[np.diag_indices(len(p))] = d[tuple(rx.stiff.T)] = d[tuple(rx.stiff.T[::-1])] = np.inf
    react = np.unique(rx.changing)
    d[np.ix_(react, react)] = np.inf
    return d.min() < ROOM


def rotors(rx):
    """((i, j), the atoms that turn with j) for every bond that can turn and makes a difference when it does: outside
    rings, another heavy atom at both ends, and no end that looks the same after a third of a turn."""
    around, kind, found = neighbours(len(rx.symbols), rx.all_bonds), kinds(rx.symbols, rx.all_bonds), []
    for i, j in map(sorted, rx.all_bonds):
        side, todo = {j}, [j]
        while todo:
            a = todo.pop()
            new = [k for k in around[a] if k not in side and (a, k) != (j, i)]
            side.update(new)
            todo += new
        if i in side:
            continue
        ends = [[k for k in around[a] if k != b] for a, b in ((i, j), (j, i))]
        if all(any(rx.symbols[k - 1] != "H" for k in end) and not (len(end) == 3 and len({kind[k] for k in end}) == 1) for end in ends):
            found.append(((i - 1, j - 1), np.array(sorted(side)) - 1))
    return found


def turn(x, axis, atoms, angle, centre):
    """x with these atoms turned about an axis through `centre`."""
    p, u = np.reshape(x, (-1, 3)).copy(), np.asarray(axis, float) / np.linalg.norm(axis)
    v = p[atoms] - centre
    p[atoms] = centre + v * np.cos(angle) + np.cross(u, v) * np.sin(angle) + np.outer(v @ u, u) * (1 - np.cos(angle))
    return p.reshape(-1)


def kicked(rx, x, axes, rng, loose=None):
    """x with one to three of its bonds turned by a random angle, or, one time in four, with every atom shaken.

    `loose` is (atoms, centre) of a molecule that lies next to the other one; it is then turned as a whole now and then.
    """
    if not axes or rng.random() < (0.5 if loose else 0.25):
        if loose and rng.random() < 0.7:
            return turn(x, rng.normal(size=3), loose[0], rng.uniform(0.5, np.pi), np.reshape(x, (-1, 3))[loose[1]])
        return x + rng.normal(scale=rng.uniform(0.1, 0.3), size=len(x))
    for _ in range(rng.integers(1, 4)):
        (i, j), atoms = axes[rng.integers(len(axes))]
        p = np.reshape(x, (-1, 3))
        x = turn(x, p[j] - p[i], atoms, np.radians(rng.uniform(60, 300)), p[i])
    return x


def sift(rx, found, right):
    """The different ones among these Descents that are right(x), the lowest first."""
    kept, seen = [], []
    for q in sorted((q for q in found if np.isfinite(q.e)), key=lambda q: q.e):
        if right(q.x):
            v = view(rx, q.x)
            if not any(apart(rx, v, w) < SAME for w in seen):
                kept.append(q)
                seen.append(v)
    return kept


def explore(pes, rx, starts, right, note, seed, keep, goal=None, loose=None, window=WINDOW):
    """The lowest structures that random turns of the bonds lead to, beginning with `starts`; at most `keep` Descents.
    It goes on until SIZE["calm"] rounds in a row have found nothing lower, or for SIZE["rounds"]."""
    rng, axes = np.random.default_rng(seed), rotors(rx)
    found = sift(rx, settle(pes, rx, starts, *ROUGH, goal), right)
    note(f"  {len(starts)} 個放鬆後，有 {len(found)} 個不同而且是對的；能轉的鍵有 {len(axes)} 根")
    calm = 0
    for n in range(SIZE["rounds"] if found else 0):
        new, best = [], found[0].e
        for _ in range(30 * SIZE["kicks"]):
            if len(new) == SIZE["kicks"]:
                break
            y = kicked(rx, found[rng.integers(min(len(found), SIZE["base"]))].x, axes, rng, loose)
            if not crowded(rx, y):
                new.append(y)
        found = sift(rx, found + settle(pes, rx, new, *ROUGH, goal), right)
        note(f"  第 {n + 1} 輪隨機轉動 {len(new)} 個，最低的又低了 {(best - found[0].e) * EV:.3f} eV，現在有 {len(found)} 個不同的")
        calm = calm + 1 if (best - found[0].e) * EV < LOWER else 0
        if calm == SIZE["calm"]:
            break
    found = [q for q in found if (q.e - found[0].e) * EV < 2 * window][:2 * keep]
    found = sift(rx, settle(pes, rx, [q.x for q in found], *CLOSE, goal), right)
    return [q for q in found if (q.e - found[0].e) * EV < window][:keep]


# --- the whole transition state drawn at random, by RDKit -------------------------------------------------

def skeleton(rx):
    """The transition state as a molecule of RDKit, with the bonds of both ends, and which atom of it has which number."""
    from rdkit import Chem

    how = Chem.SmilesParserParams()
    how.removeHs = False
    m = Chem.RWMol(Chem.MolFromSmiles(rx.smiles.split(">>")[0], how))
    at = {a.GetAtomMapNum(): a.GetIdx() for a in m.GetAtoms()}
    for i, j in rx.breaking:
        m.GetBondBetweenAtoms(at[i], at[j]).SetBondType(Chem.BondType.SINGLE)
    for i, j in rx.forming:
        m.AddBond(at[i], at[j], Chem.BondType.SINGLE)
    for i in {i for pair in rx.breaking + rx.forming for i in pair}:
        m.GetAtomWithIdx(at[i]).SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    m = m.GetMol()
    m.UpdatePropertyCache(strict=False)
    Chem.SanitizeMol(m, Chem.SANITIZE_SYMMRINGS | Chem.SANITIZE_SETCONJUGATION | Chem.SANITIZE_SETHYBRIDIZATION)
    return m, at


def draw(m, at, goal, seed):
    """The whole transition state drawn at random by RDKit from the distances its atoms may have, or None.

    The bonds that change get the lengths in `goal`. The angles at the atoms that react are left open, so any neighbour
    of a silicon with five of them can end up opposite to what comes in or to what leaves.
    """
    from rdkit import DistanceGeometry
    from rdkit.Chem import rdDistGeom

    B, angles = rdDistGeom.GetMoleculeBoundsMatrix(m, doTriangleSmoothing=False), {}

    def bound(i, j, low, high):                 # above the diagonal the longest distance, below it the shortest
        B[min(i, j), max(i, j)], B[max(i, j), min(i, j)] = high, low

    for (i, j), length in goal.items():
        bound(at[i], at[j], length - 0.03, length + 0.03)
    for c in sorted({at[i] for pair in goal for i in pair}):
        near = [(a.GetIdx(), (B[c, a.GetIdx()] + B[a.GetIdx(), c]) / 2) for a in m.GetAtomWithIdx(c).GetNeighbors()]
        for (i, u), (j, v) in combinations(sorted(near), 2):
            if m.GetBondBetweenAtoms(i, j) is None:
                low, high = angles.get((i, j), (0, np.inf))                 # two atoms can share two neighbours
                shortest = np.sqrt(u * u + v * v - 2 * u * v * np.cos(np.radians(SHARPEST)))
                angles[i, j] = max(low, shortest), min(high, u + v)
    for (i, j), (low, high) in angles.items():
        bound(i, j, min(low, high - 0.1), high)
    DistanceGeometry.DoTriangleSmoothing(B)
    p = rdDistGeom.EmbedParameters()
    p.SetBoundsMat(B)
    p.randomSeed, p.useRandomCoords, p.maxIterations, p.ignoreSmoothingFailures = seed, True, 50, True
    p.embedFragmentsSeparately = False          # else RDKit objects to a silicon with five bonds
    if rdDistGeom.EmbedMolecule(m, p) < 0:
        return None
    return m.GetConformer().GetPositions()[[at[i] for i in sorted(at)]].reshape(-1)


def conformers(smiles, numbers, count, seed):
    """Structures of a molecule by itself from RDKit, the atoms in the order of their numbers."""
    from rdkit import Chem
    from rdkit.Chem import rdDistGeom

    how = Chem.SmilesParserParams()
    how.removeHs = False
    m = Chem.MolFromSmiles(smiles, how)
    at, p = {a.GetAtomMapNum(): a.GetIdx() for a in m.GetAtoms()}, rdDistGeom.ETKDGv3()
    p.randomSeed, p.useRandomCoords = seed, True
    found = rdDistGeom.EmbedMultipleConfs(m, count, p)
    return [m.GetConformer(i).GetPositions()[[at[n] for n in numbers]].reshape(-1) for i in found]


# --- the jobs ---------------------------------------------------------------------------------------------

def check(device, note):
    """Are the models the same as ours? The barrier of a small made-up reaction; and the silanol, relaxed on both."""
    small, (symbols, x, _), q = known()["small"], start("silanol"), dict(kcal={}, silanol={})
    for key, name in MODELS.items():
        ts, *parts = [Model(key, part["symbols"], device).both(np.ravel(part["x"]))[0] for part in [small["ts"], *small["reactants"]]]
        q["kcal"][key], ours = (ts - sum(parts)) * KCAL, small["kcal"][key]
        note(f"  小例子的能障，{name}：{q['kcal'][key]:.2f}，我們算的是 {ours:.2f} kcal/mol")
        if abs(q["kcal"][key] - ours) > SAME_KCAL:
            raise ValueError(f"{name} 和我們的不同：小例子的能障是 {q['kcal'][key]:.2f}，應該是 {ours:.2f} kcal/mol。請檢查模型檔和 fairchem-core 的版本")
        molecule = Molecule(symbols, bonded(symbols, x))
        q["silanol"][key] = refine(Model(key, symbols, device), molecule, x, note, climbing=False)["e"]
    return dict(q, said="eSEN 和 UMA 都和我們的相符")


class Search:
    """One reaction on the models: its jobs, and what they have found so far, one file for each in `folder`."""

    def __init__(self, out, short, device):
        self.rx, self.short, self.folder, self.device, self.surfaces = Reaction(short), short, out / "model" / short, device, {}
        self.alone, self.smiles, self.numbers = self.rx.alone()
        self.apart = Molecule(self.rx.symbols, self.rx.bonds["reactant"])       # both reactants, no bond changing
        self.isomer = self.rx.isomer(start(f"{short}_reactant")[1])

    def pes(self, key, alone=False):
        if (key, alone) not in self.surfaces:
            self.surfaces[key, alone] = Model(key, (self.alone if alone else self.rx).symbols, self.device)
        return self.surfaces[key, alone]

    def right(self, x):
        return intact(self.rx, x) and self.rx.isomer(x) == self.isomer

    def right_alone(self, x):
        return intact(self.alone, x) and self.rx.isomer(x, self.numbers) == self.isomer

    def found(self, name):
        return read(self.folder / f"{name}.json")

    def job(self, name, run, after=()):
        return Job(f"{self.short}.{name}", self.folder / f"{name}.json", run, after)

    # What is on the disk ...

    def passes(self):
        """{name: result} of every start that has been followed so far."""
        return {path.stem: read(path) for path in sorted(self.folder.glob("pass.*.json"))}

    def connecting(self, upto=None):
        """[(name, result)] of the different passes with the reactant on one side and the product on the other, lowest first;
        only those that were known after round `upto`, if that is given."""
        def round_of(name):                     # pass.n2a.3 comes from the second round of near()
            return int(name[6]) if name[5] == "n" else 0

        good = [(name, q) for name, q in self.passes().items() if q.get("verdict") == "yes" and (upto is None or round_of(name) <= upto)]
        kept = []
        for name, q in sorted(good, key=lambda item: item[1]["e"]):
            if not any(apart(self.rx, q["x"], other["x"]) < SAME for _, other in kept):
                kept.append((name, q))
        return kept

    def times(self, name):
        """How many climbs, each from random numbers of its own, have ended at this pass. Once is little: then there may
        be a lower one that nothing has found yet."""
        q = self.passes()
        return sum(other == name or p.get("same") == name or p.get("verdict") == "yes" and apart(self.rx, p["x"], q[name]["x"]) < SAME
                   for other, p in q.items())

    def hessian(self, name):
        """The curvature on eSEN that was stored with this result."""
        return np.load(self.folder / f"{name}.npz")["H"].astype(float)

    def store_hessian(self, name, H):
        path = self.folder / f"{name}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, H=np.asarray(H, np.float32))

    # ... and what each job does.

    def look_alone(self, share, note):
        """Conformers of the large reactant, from random ones that RDKit makes; the first share has the project's own as well."""
        starts = [x for x in conformers(self.smiles, self.numbers, SIZE["conformers"], share) if self.right_alone(x)]
        note(f"  大的反應物，RDKit 隨機產生了 {len(starts)} 個能用的結構")
        if share == 1:
            starts.append(start(f"{self.short}_large")[1])
        if not starts:
            return dict(found=[], said="RDKit 畫不出來")
        found = explore(self.pes("esen", True), self.alone, starts, self.right_alone, note, share, SIZE["keep"])
        return dict(found=[dict(x=q.x.tolist(), e=q.e) for q in found])

    def finish_alone(self, note):
        """What all shares have found, searched once more together, and the lowest relaxed to the end on both models."""
        starts = [np.array(q["x"]) for share in range(1, REACTANT_SHARES + 1) for q in self.found(f"large.{share}").get("found", [])]
        kept = [dict(start=q.x) for q in explore(self.pes("esen", True), self.alone, starts, self.right_alone, note, 0, SIZE["keep"])]
        for k, p in enumerate(kept):
            for key in MODELS:
                q = bottom(self.pes(key, True), self.alone, np.array(p["x"]) if "x" in p else p["start"], note)
                p[key] = q["e"]
                if key == "esen":
                    p.update(x=q["x"], fmax=q["fmax"], settled=q["settled"], n_negative=q["n_negative"])
                    self.store_hessian(f"large.{k}", self.pes(key, True).hessian(np.array(q["x"])))
            p.update(hessian=f"large.{k}", start=p["start"].tolist())
        return dict(found=kept, said=f"最低的 {len(kept)} 個構形，eSEN 差 " + "、".join(f"{(p['esen'] - kept[0]['esen']) * EV:.3f}" for p in kept) + " eV")

    def goal(self, pattern):
        """{pair of atoms: the length it is held at} for multiples of the covalent lengths, or for lengths in A."""
        return dict(zip(self.rx.breaking + self.rx.forming, pattern))

    def drawings(self, goal, count, seed):
        from rdkit import rdBase

        quiet = rdBase.BlockLogs()              # works as long as it exists
        (m, at), starts, began = skeleton(self.rx), [], time.time()
        for k in range(10 * count):
            if len(starts) == count or time.time() - began > PATIENCE:
                break
            x = draw(m, at, goal, seed + k)
            if x is not None and self.right(x) and not crowded(self.rx, x):
                starts.append(x)
        return starts

    def draw(self, n, share, note):
        """Random transition states with the bonds that change held as in pattern n, the lowest ones."""
        goal = self.goal([r * self.rx.scale(pair) for r, pair in zip(PATTERNS[self.short][n - 1], self.rx.breaking + self.rx.forming)])
        starts = self.drawings(goal, SIZE["drawings"], 100000 * n + 10000 * share)
        note(f"  第 {n} 種鍵長，隨機畫了 {len(starts)} 個：" + "、".join(f"{label} {goal[pair]:.2f}" for label, pair in zip(self.rx.labels, goal)))
        found = explore(self.pes("esen"), self.rx, starts, self.right, note, 10 * n + share, SIZE["keep"], goal)
        return dict(found=[dict(x=q.x.tolist(), e=q.e) for q in found], drawn=len(starts))

    def near(self, n, share, base, note):
        """Around the best pass so far, or around the best one of another kind: its four bonds held, everything else random."""
        name, q = base
        goal = self.goal(q["lengths"])
        starts = [np.array(q["x"])] + self.drawings(goal, SIZE["near_drawings"], 1000000 * n + 10000 * share)
        note(f"  在 {name} 附近再找，另外畫了 {len(starts) - 1} 個")
        found = explore(self.pes("esen"), self.rx, starts, self.right, note, 1000 * n + share, SIZE["near_keep"], goal, window=NEAR_WINDOW)
        return dict(found=[dict(x=p.x.tolist(), e=p.e) for p in found], drawn=len(starts) - 1, base=name)

    def crest(self, x, note):
        """Push the four bonds along the reaction and back, together, and relax the rest each time: the highest point on
        that line is where the climb begins. The lengths in PATTERNS are only guesses; one that is 0.2 A off can be so far
        down the slope that nothing there points to the pass any more."""
        rx, pes, now = self.rx, self.pes("esen"), np.array(lengths(self.rx, x))
        sign = np.array([1] * rx.breaks + [-1] * (len(now) - rx.breaks))
        shortest = np.array([rx.scale(pair) for pair in rx.breaking + rx.forming])

        def energies(shifts):                   # without the springs; none for a structure that has come apart
            held = [self.goal(np.maximum(now + h * sign, shortest)) for h in shifts]
            tops = settle(pes, rx, [x] * len(shifts), *CLOSE, held)
            return [(e if self.right(q.x) else -np.inf, h, q.x) for h, q, (e, _) in zip(shifts, tops, pes.many([q.x for q in tops]))]

        line = energies(PUSHED)
        note("    四根鍵一起往前推 Å：" + "  ".join(f"{h:+.1f} {(e - line[0][0]) * EV:+.2f}" for e, h, _ in line) + " eV")
        inside = max(line[1:-1], key=lambda p: p[0])
        if inside[0] <= max(line[0][0], line[-1][0]):
            note("    能量沒有最高點，從原來的地方開始爬")
            return x
        return max([inside, *energies([inside[1] - 0.05, inside[1] + 0.05])], key=lambda p: p[0])[2]

    def climb(self, name, x, note):
        """From a guess up to the pass, and down on both sides. One that is known already is not followed again."""
        rx, pes, x = self.rx, self.pes("esen"), np.asarray(x, float)
        others = {other: q for other, q in self.passes().items() if other != name}
        for other, q in others.items():
            if apart(rx, x, q["start"]) < SAME_START:
                return dict(start=x.tolist(), same=q.get("same", other), said=f"和 {other} 的起點一樣")
        q = refine(pes, rx, x if ".project." in name else self.crest(x, note), note)
        q.update(start=x.tolist(), lengths=lengths(rx, q["x"]), sides=None, verdict=None)
        for other, o in others.items():
            if o.get("verdict") and q["settled"] and apart(rx, q["x"], o["x"]) < SAME:
                return dict(start=x.tolist(), same=other, e=q["e"], said=f"和 {other} 是同一個山口")
        best = min((o["e"] for o in others.values() if o.get("verdict") == "yes"), default=np.inf)
        if not q["settled"] or q["n_negative"] != 1:
            return dict(q, verdict="open", said="沒停穩" if not q["settled"] else f"有 {q['n_negative']} 個虛頻")
        if (q["e"] - best) * EV > TOO_HIGH:
            return dict(q, verdict="high", said=f"比最好的山口高 {(q['e'] - best) * EV:.2f} eV，不用查兩側")
        self.store_hessian(name, pes.hessian(np.array(q["x"])))
        q["sides"] = self.slide(q, note)
        q["verdict"] = verdict(q["sides"])
        if q["verdict"] == "yes":
            left = next(side for side in q["sides"] if side["end"] == "reactant")
            if rx.isomer(left["x"]) != self.isomer:
                q["verdict"] = "isomer"
        return dict(q, said="；".join(map(said, q["sides"])) + ("，但不是專案的那個異構物" if q["verdict"] == "isomer" else ""))

    def slide(self, q, note):
        """0.30 A to either side of a pass along its imaginary mode, then down until it is clear where that leads."""
        x, v = np.array(q["x"]), np.array(q["mode"])
        v *= SIDE_STEP / largest_force(v)

        def enough(y, e, force):
            return force < ARRIVE and e < q["e"] and landing(self.rx, y)["how"] in ("same", "swapped")

        sides = []
        for d in settle(self.pes("esen"), self.rx, [x + v, x - v], *SIDE, longest=CAREFUL, enough=enough):
            settled = d.e < q["e"] and (d.force < SIDE[0] or enough(d.x, d.e, d.force))
            sides.append(dict(landing(self.rx, d.x), settled=bool(settled), steps=d.steps, eV=(d.e - q["e"]) * EV, fmax=d.force, x=d.x.tolist()))
            note(f"    {d.steps} 步，比山口低 {-sides[-1]['eV']:.2f} eV，{said(sides[-1])}")
        return sides

    def on_uma(self, name, note):
        """A pass of eSEN on the other model, which does not always agree on which one is the lowest."""
        p = self.found(name)
        q = refine(self.pes("uma"), self.rx, np.array(p["x"]), note, follow=np.array(p["mode"]))
        return dict(q, of=name, apart=apart(self.rx, p["x"], q["x"]), lengths=lengths(self.rx, q["x"]))

    def look_complex(self, share, note):
        """The two reactants next to each other: from the project's own structure, or from where the best passes lead."""
        starts = [start(f"{self.short}_reactant")[1]] if share == 1 else [
            np.array(side["x"]) for _, q in self.connecting()[:SIZE["uma"]] for side in q["sides"] if side["end"] == "reactant"]
        if not starts:
            return dict(found=[], said="還沒有接對的山口")
        return dict(found=[dict(x=q.x.tolist(), e=q.e) for q in self.explore_complex(starts, share, note)])

    def explore_complex(self, starts, seed, note):
        """The small molecule is also turned as a whole now and then, about its oxygen."""
        small = np.array(self.rx.parts[1][1]) - 1
        oxygen = next(i for i in small if self.rx.symbols[i] == "O")
        return explore(self.pes("esen"), self.apart, starts, self.right_complex, note, seed, SIZE["keep"], loose=(small, oxygen))

    def right_complex(self, x):
        return self.rx.bonded(x) == self.rx.bonds["reactant"] and self.rx.isomer(x) == self.isomer

    def finish_complex(self, note):
        """What all shares have found, searched once more together; the lowest and the project's own, to the end on eSEN."""
        reactant, found = self.apart, [np.array(q["x"]) for share in range(1, REACTANT_SHARES + 1) for q in self.found(f"complex.{share}").get("found", [])]
        starts, kept = [("project", start(f"{self.short}_reactant")[1])], []
        if found:
            starts += [("lowest", q.x) for q in self.explore_complex(found, 0, note)[:1]]
        for who, x in starts:
            q = bottom(self.pes("esen"), reactant, x, note)
            if any(apart(self.rx, q["x"], p["x"]) < SAME for p in kept):
                kept[0]["who"] = "both"
                continue
            self.store_hessian(f"complex.{who}", self.pes("esen").hessian(np.array(q["x"])))
            kept.append(dict(who=who, x=q["x"], esen=q["e"], fmax=q["fmax"], settled=q["settled"], n_negative=q["n_negative"],
                             right=self.right_complex(q["x"]), hessian=f"complex.{who}"))
        return dict(found=kept, said="找到的和專案的是同一個" if len(kept) == 1 else f"找到的比專案的低 {(kept[0]['esen'] - kept[1]['esen']) * EV:.3f} eV")

    def pick(self, note):
        """What DFT is to look at: the passes that one of the models takes for the lowest, within BAND, and the reactants."""
        passes, uma = self.connecting(), {}
        for path in self.folder.glob("uma.*.json"):
            q = read(path)
            if q["settled"] and q["n_negative"] == 1:
                uma[q["of"]] = q["e"]
        low, low_uma = min((q["e"] for _, q in passes), default=0), min(uma.values(), default=0)

        def above(name, q):                     # eV above the lowest one, by the model that likes it better
            return min((q["e"] - low) * EV, (uma[name] - low_uma) * EV if name in uma else np.inf)

        ranked = [dict(name=name, x=q["x"], mode=q["mode"], esen=q["e"], uma=uma.get(name), above=above(name, q), hessian=name,
                       lengths=q["lengths"], cm=q["cm"][0]) for name, q in sorted(passes, key=lambda item: (above(*item), item[1]["e"]))]
        first = min(MOST_DFT, sum(p["above"] <= BAND for p in ranked))
        large = self.found("large")["found"]
        alone = [min(large, key=lambda p: p[key]) for key in MODELS]
        return dict(ts=ranked[:first + SPARE], first=first, large=alone[:1] if alone[0] is alone[1] else alone,
                    complex=self.found("complex")["found"], said=f"交給 DFT 的過渡態有 {first} 個")

    def bases(self, best):
        """What the shares of a round start from: the best pass, and the best one whose bonds are at other lengths."""
        other = next((item for item in best[1:] if np.abs(np.subtract(item[1]["lengths"], best[0][1]["lengths"])).max() > OTHER_KIND
                      and (item[1]["e"] - best[0][1]["e"]) * EV < TOO_HIGH), best[0])
        return [best[0] if share % 2 == 0 else other for share in range(SHARES)]

    # In which order.

    def plan(self, over):
        """The jobs that can be named by now, in groups: what comes last in the reaction first. `over(job)`: done, or given up."""
        def follow(source, title):
            """A pass job for every structure that the job `source` has kept."""
            return [self.job(f"pass.{title}.{k}", lambda note, x=q["x"], name=f"pass.{title}.{k}": self.climb(name, x, note))
                    for k, q in enumerate(self.found(source).get("found", []), 1)]

        large = [self.job(f"large.{share}", lambda note, share=share: self.look_alone(share, note)) for share in range(1, REACTANT_SHARES + 1)]
        large.append(self.job("large", self.finish_alone, after=large[:]))
        complexes = [self.job("complex.1", lambda note: self.look_complex(1, note))]
        draws = [(n, share) for share in range(1, SHARES + 1) for n in range(1, len(PATTERNS[self.short]) + 1)]
        drawn = [self.job(f"draw.{n}.{share}", lambda note, n=n, share=share: self.draw(n, share, note)) for n, share in draws]
        seed = dict(rxn6="rxn6_seed", rxn7="rxn7_ts").get(self.short)
        climbs = [self.job("pass.project.1", lambda note: self.climb("pass.project.1", start(seed)[1], note))] if seed else []
        for n, share in draws:
            climbs += follow(f"draw.{n}.{share}", f"{n}{'abcdef'[share - 1]}")
        groups, before, low = [climbs, drawn, large, complexes], climbs + drawn, None
        for n in range(1, SIZE["nears"] + 1):
            if not all(map(over, before)):
                return groups
            best = self.connecting(upto=n - 1)
            if not best or low is not None and (low - best[0][1]["e"]) * EV < LOWER:
                break                           # nothing to go on with, or the last round gained nothing
            low, bases = best[0][1]["e"], self.bases(best)
            shares = [self.job(f"near.{n}.{share}", lambda note, n=n, share=share, base=base: self.near(n, share, base, note))
                      for share, base in enumerate(bases, 1)]
            more = [job for share in range(1, len(bases) + 1) for job in follow(f"near.{n}.{share}", f"n{n}{'abcdef'[share - 1]}")]
            groups[:0], before = [more, shares], more + shares
        if not all(map(over, before)):
            return groups
        uma = [self.job(f"uma.{name[5:]}", lambda note, name=name: self.on_uma(name, note)) for name, _ in self.connecting()[:SIZE["uma"]]]
        complexes += [self.job(f"complex.{share}", lambda note, share=share: self.look_complex(share, note)) for share in range(2, REACTANT_SHARES + 1)]
        last = self.job("complex", self.finish_complex, after=complexes[:])
        return [[self.job("pick", self.pick, after=[*uma, *large, last])], [last], uma, *groups]
