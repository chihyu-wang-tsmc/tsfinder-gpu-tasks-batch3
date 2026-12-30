"""找山口、往兩側滑下去、認出停在哪裡。模型和 DFT 都用這一份。

過渡態是反應路上的最高點，像翻山一定要過的山口，程式裡叫 pass。能量是 Ha，長度是 Å。
"""
import numpy as np
from scipy.optimize import linear_sum_assignment

from reactions import kinds

EV, KCAL, CM = 27.211386245988, 627.5094740631, 521.47      # Ha -> eV, kcal/mol; sqrt(eV / A^2 / amu) -> cm^-1
MASS = {"H": 1.008, "C": 12.011, "N": 14.007, "O": 15.999, "Si": 28.085, "Cl": 35.45}
SETTLED, TO_GAIN = 0.0005, 0.0005               # Ha/A; eV that the quadratic model still sees below
GAIN_COSTLY = 0.002                             # eV, the same with an exact Hessian where that takes hours
SOFT, UP, DOWN, MOST = 0.001, 0.10, 0.20, 80    # Ha/A^2; A that an atom moves at most in one step; steps
RENEW, RENEW_COSTLY = 10, 40                    # steps on one exact Hessian; where that takes hours (DFT)
PUSHES, PUSH = 3, 0.25                          # rounds; A
EXPECTED = 0.003                                # Ha/A that the forces may be off after a step of full length
SPRING = 1.0                                    # Ha/A^2, on bonds that are held at a length
STIFF_BOND, STIFF_ANGLE, LOOSE = 1.0, 0.1, 0.02         # Ha/A^2, a rough curvature to begin with
LONGEST, CAREFUL = 0.25, 0.10                   # A that an atom moves in one step of settle() at most; the same down from a pass
MEMORY = 20                                     # steps that settle() remembers
SIDE_STEP = 0.30                                # A to either side of a pass, as in tsfind
SAME = 0.06                                     # A in apart(); copies of one pass were up to 0.02 apart, one turned ethyl is 0.11


# --- directions ---------------------------------------------------------------------------------

def largest_force(g):
    return float(np.linalg.norm(np.asarray(g).reshape(-1, 3), axis=1).max())


def shape_only(weight, centred):
    """An orthonormal basis of all ways to move the atoms except shifting and turning the whole molecule."""
    shifts = [np.tile(e, (len(centred), 1)) for e in np.eye(3)]
    turns = [np.cross(e, centred) for e in np.eye(3)]
    whole = np.array([(weight[:, None] * v).ravel() for v in shifts + turns]).T
    u, size, _ = np.linalg.svd(whole, full_matrices=True)
    return u[:, int((size > 1e-4 * size[0]).sum()):]        # a linear molecule turns in two ways only


def directions(H, x):
    """(curvature, direction) of every way to change the shape, from the most downward one up; directions in columns."""
    p = np.asarray(x).reshape(-1, 3)
    Q = shape_only(np.ones(len(p)), p - p.mean(0))
    lam, V = np.linalg.eigh(Q.T @ H @ Q)
    return lam, Q @ V


def frequencies(H, x, symbols):
    """All vibrations in cm^-1, imaginary ones as negative numbers, as Gaussian and PySCF work them out."""
    m, p = np.array([MASS[s] for s in symbols]), np.asarray(x).reshape(-1, 3)
    Q, w = shape_only(np.sqrt(m), p - m @ p / m.sum()), np.repeat(m, 3) ** -0.5
    lam = np.linalg.eigvalsh(Q.T @ (H * EV * np.outer(w, w)) @ Q)
    return np.sign(lam) * CM * np.sqrt(np.abs(lam))


def stretch(x, pairs):
    """The distances of these pairs of atoms, and the matrix that turns a small step into the change of each."""
    p, (i, j), rows = np.asarray(x).reshape(-1, 3), pairs.T, np.arange(len(pairs))
    d = np.linalg.norm(p[i] - p[j], axis=1)
    B = np.zeros((len(pairs), len(p), 3))
    B[rows, i], B[rows, j] = (p[i] - p[j]) / d[:, None], (p[j] - p[i]) / d[:, None]
    return d, B.reshape(len(pairs), -1)


def reaction_in(rx, x, U):
    """How much of the reaction is in each direction, A per A: bonds that break grow while those that form shrink."""
    change = stretch(x, rx.changing)[1] @ U
    return np.abs(change[:rx.breaks].sum(0) - change[rx.breaks:].sum(0))


def along_arcs(rx, x, s):
    """x + s, with the parts of the molecule that turn going along arcs.

    On a straight line their bonds would stretch, and the stiff forces from that would drown the weak ones that matter
    here. So every distance between two atoms that are bonded, or bonded to the same atom, changes by what s means to
    first order and by nothing more.
    """
    d, B = stretch(x, rx.stiff)
    want, y = d + B @ s, x + s
    for _ in range(30):
        d, B = stretch(y, rx.stiff)
        fix = np.linalg.pinv(B, rcond=0.03) @ (want - d)
        y = y + fix
        if np.abs(fix).max() < 1e-7:
            break
    return y


def felt(rx, H, g, x):
    """The curvature that steps along arcs feel: H without the part that comes from bonds under force turning."""
    p, H = np.asarray(x).reshape(-1, 3), H.copy()
    d, B = stretch(x, rx.stiff)
    for (i, j), r, f in zip(rx.stiff, d, np.linalg.pinv(B, rcond=0.03).T @ g):
        u = (p[i] - p[j]) / r
        turn, a, b = f / r * (np.eye(3) - np.outer(u, u)), slice(3 * i, 3 * i + 3), slice(3 * j, 3 * j + 3)
        H[a, a] -= turn
        H[b, b] -= turn
        H[a, b] += turn
        H[b, a] += turn
    return H


def updated(H, s, y):
    """Bofill's update of the curvature after a step s that changed the gradient by y."""
    e, ss = y - H @ s, float(s @ s)
    ee, es = float(e @ e), float(e @ s)
    if ss < 1e-12 or ee < 1e-12:
        return H
    phi = es * es / (ee * ss)
    one = np.outer(e, e) / es if abs(es) > 1e-12 else 0.0
    two = (np.outer(e, s) + np.outer(s, e)) / ss - es * np.outer(s, s) / ss ** 2
    H = H + phi * one + (1 - phi) * two
    return (H + H.T) / 2


# --- many structures down at once -----------------------------------------------------------------------

def softness(H):
    """How far each force moves the atoms: the inverse of H, with every direction taken as one that curves upward."""
    lam, U = np.linalg.eigh(H)
    return (U / np.maximum(np.abs(lam), LOOSE)) @ U.T


class Descent:
    """One structure on its way down: L-BFGS steps on top of a rough curvature that knows the bonds and the angles."""

    def __init__(self, rx, x, goal, longest, H=None):
        self.rx, self.trial, self.longest, self.cap = rx, np.array(x, float), longest, longest / 2
        self.rough, self.soft = H is None, None if H is None else softness(H)
        self.pairs, self.want = (np.array(list(goal)) - 1, np.array(list(goal.values()))) if goal else (None, None)
        bonds = {tuple(sorted(i - 1 for i in pair)) for pair in rx.all_bonds}
        free = set() if goal else {tuple(sorted(pair)) for pair in rx.changing.tolist()}
        self.k = np.array([STIFF_BOND if tuple(pair) in bonds - free else STIFF_ANGLE for pair in rx.stiff.tolist()])
        self.x = self.e = self.g = None
        self.force = np.inf
        self.past, self.steps, self.going = [], 0, True

    def held(self, x, e, g):
        """With the springs on the bonds that are held."""
        if self.pairs is None:
            return e, g
        d, B = stretch(x, self.pairs)
        return e + SPRING * float(((d - self.want) ** 2).sum()) / 2, g + SPRING * (d - self.want) @ B

    def take(self, e, g):
        """What there is at self.trial: go there, or back if it went up."""
        e, g = self.held(self.trial, e, np.asarray(g, float))
        if not (np.isfinite(e) and np.isfinite(g).all()):
            self.going, self.e = False, np.inf if self.e is None else self.e
            self.x = self.trial if self.x is None else self.x
            return
        if self.x is not None:
            s, y = self.trial - self.x, g - self.g
            if (g + self.g) @ s / 2 > 1e-4:     # from the forces: the energies of a model are less smooth
                self.cap, self.past = min(self.cap, largest_force(s)) / 2, []
                self.going = self.cap > 1e-4
                return
            if s @ y > 1e-9:
                self.past = [*self.past, (s, y)][-MEMORY:]
            self.cap = min(self.longest, 1.3 * self.cap)
        self.x, self.e, self.g, self.steps = self.trial, e, g, self.steps + 1

    def go(self):
        if self.rough and (self.steps % 15 == 1 or not self.past):
            _, B = stretch(self.x, self.rx.stiff)
            self.soft = np.linalg.inv(B.T @ (self.k[:, None] * B) + LOOSE * np.eye(len(self.x)))
        z, done = self.g.copy(), []
        for s, y in reversed(self.past):
            a = (s @ z) / (s @ y)
            z -= a * y
            done.append((a, s, y))
        z = self.soft @ z
        for a, s, y in reversed(done):
            z += (a - (y @ z) / (s @ y)) * s
        self.trial = self.x - z * min(1.0, self.cap / max(largest_force(z), 1e-12))


def settle(pes, rx, starts, fmax, steps, goal=None, longest=LONGEST, enough=None, H=None):
    """Relax many structures at once, with the bonds in `goal` held there by springs; `goal` can be a list with one for
    each. `H` is a curvature to begin with, if there is a better one than from the bonds. One Descent for each, in order.

    One is finished when its force is below `fmax`, or where `enough(x, e, force)` is true."""
    every = [Descent(rx, x, goal[k] if isinstance(goal, list) else goal, longest, H) for k, x in enumerate(starts)]
    for _ in range(steps):
        now = [q for q in every if q.going]
        if not now:
            break
        for q, (e, g) in zip(now, pes.many([q.trial for q in now])):
            q.take(e, g)
            if q.going:
                q.force = largest_force(q.g)
                q.going = not (q.force < fmax or enough and enough(q.x, q.e, q.force))
            if q.going:
                q.go()
    return every


# --- all the way down, or up to the pass itself ---------------------------------------------------

def tighten(pes, rx, x, climbing, note, follow=None, H=None, exact=True, most=MOST):
    """Relax completely: down along every direction, except up along the reaction's own one if `climbing`.

    With `follow`, that is the direction that continues the one given. Without it, whenever there is an exact Hessian it
    is the one with most of the reaction in it among those that curve downward, and between two of them the one that
    continues the last. All others go down, also where the surface curves downward. A small force is not enough where
    the molecule is soft, so it also asks how much the quadratic model could still gain.

    `H` is a Hessian to begin with, from a cheaper surface or from a structure nearby; without it the surface works one
    out. On the way it is updated from the forces. A cheap surface works out an exact one every RENEW steps. A costly one
    (`pes.costly`) does so only after RENEW_COSTLY steps, and at the end, to see whether it really is the end; with
    `exact` False not even there. The steps get shorter when the forces are not what the quadratic model said.
    Returns (x, the reaction's direction there, steps, whether it settled).
    """
    given, costly = follow is not None, getattr(pes, "costly", False)
    (e, g), step, reach = pes.both(x), 0, 0.5
    H, age = (pes.hessian(x), 0) if H is None else (H, 1)       # age 0: this is the exact Hessian of x
    while True:
        lam, U = directions(felt(rx, H, g, x), x)
        t, sinking = None, np.ones(len(lam), bool)
        if climbing:
            if age or given:
                t = int(np.argmax(np.abs(U.T @ follow)))
            else:
                t = int(np.argmax(reaction_in(rx, x, U[:, :max(int((lam < 0).sum()), 1)])))
            follow, sinking[t] = U[:, t], False
        q, k = U.T @ g, np.maximum(np.abs(lam), SOFT)
        left = float((q ** 2 / k).sum()) / 2 * EV
        if largest_force(g) < SETTLED and left < (GAIN_COSTLY if costly and not age else TO_GAIN) and (t is None or lam[t] < 0):
            if not age or not exact:
                return x, follow, step, True
            H, age = pes.hessian(x), 0
            continue
        if step == most:
            return x, follow, step, False
        sink = U[:, sinking] @ (-q[sinking] / k[sinking])
        sink *= min(1.0, reach * DOWN / max(largest_force(sink), 1e-12))
        climb = np.zeros_like(x) if t is None else follow * (q[t] / k[t])
        climb *= min(1.0, reach * UP / max(largest_force(climb), 1e-12))
        x1, step = along_arcs(rx, x, sink + climb), step + 1
        s, (e1, g1) = x1 - x, pes.both(x1)
        climb = np.zeros_like(x) if t is None else follow * (follow @ s)
        got, off = (g + g1) @ (s - climb) / 2 * EV, largest_force(g1 - g - H @ s)
        note(f"    第 {step} 步：{(e1 - e) * EV:+.4f} eV，受力 {largest_force(g1):.5f}，估計還能低 {left:.4f} eV")
        H = updated(H, s, g1 - g)
        shrink = min(1.5, max(0.5, (EXPECTED / max(off, 1e-12)) ** 0.5))
        if got > 5e-4:                          # it went up where it should go down: go back, a bit wiser
            reach *= 0.5
            if age > 1 and not costly:
                H, age = pes.hessian(x), 0
            continue
        reach = min(1.0, reach * shrink)
        x, e, g, age = x1, e1, g1, age + 1
        if exact and age >= (RENEW_COSTLY if costly else RENEW):
            H, age = pes.hessian(x), 0


def look(pes, rx, x, mode=None):
    """What there is at x with an exact Hessian: dict(x, mode, e, fmax, left, n_negative, cm), and the other directions
    that curve downward, in rows. `mode` is the reaction's own direction, where there is one."""
    x = np.asarray(x, float).reshape(-1)
    H, (e, g) = pes.hessian(x), pes.both(x)
    cm, (lam, U) = frequencies(H, x, rx.symbols), directions(H, x)
    extra = [i for i in range(len(lam)) if lam[i] < 0]
    if mode is not None:
        t = int(np.argmax(np.abs(U.T @ mode)))
        mode, extra = U[:, t], [i for i in extra if i != t]
    left = float(((U.T @ g) ** 2 / np.maximum(np.abs(lam), SOFT)).sum()) / 2 * EV
    return dict(x=x.tolist(), mode=None if mode is None else mode.tolist(), e=e, fmax=largest_force(g), left=left,
                n_negative=int((cm < 0).sum()), cm=cm[:6].tolist()), U[:, extra].T


def refine(pes, rx, x, note, climbing=True, follow=None, H=None):
    """Tighten, count, push away from the imaginary modes that should not be there, and again.

    Returns what look() says of the last structure, and in it whether it settled and the steps of every round."""
    x, steps = np.asarray(x, float).reshape(-1), []
    while True:
        x, mode, step, settled = tighten(pes, rx, x, climbing, note, follow, H)
        q, extra = look(pes, rx, x, mode)
        steps.append(step)
        q.update(settled=settled, steps=steps)
        note(f"  {'停穩' if settled else '還沒停穩'}，走了 {step} 步，虛頻 {q['n_negative']} 個，最低的頻率 "
             + "、".join(f"{v:.0f}" for v in q["cm"][:3]) + " cm-1")
        if not settled or not len(extra) or len(steps) > PUSHES:
            return q
        note(f"  有 {len(extra)} 個和反應無關的方向還往下彎，推開再放鬆，第 {len(steps)} 輪")
        H = pes.hessian(x) if getattr(pes, "costly", False) else None       # a good one to go on with
        for v in extra:
            v = v * PUSH / largest_force(v)
            x = min((along_arcs(rx, x, v), along_arcs(rx, x, -v)), key=lambda y: pes.both(y)[0])
        if follow is not None:
            follow = np.asarray(q["mode"])


# --- where a side of the pass ends -------------------------------------------------------------------

def molecules(bonds, symbols):
    """A key for which molecules these bonds make, whatever the numbers of equivalent atoms."""
    return tuple(sorted(kinds(symbols, bonds).values()))


def landing(rx, x):
    """Which end of the reaction this structure is: dict(end, how, less, more).

    end is "reactant", "product" or None. how is "same" when every bond is as the SMILES says; "swapped" when the
    molecules are the right ones but equivalent atoms have changed places; "leaning" when some, but not all, of the
    bonds of the other end are there on top of its own. less and more: the bonds that differ from the closer end.
    """
    have = rx.bonded(x)
    differ = {end: (sorted(map(rx.label, bonds - have)), sorted(map(rx.label, have - bonds))) for end, bonds in rx.bonds.items()}
    near = min(differ, key=lambda end: len(differ[end][0]) + len(differ[end][1]))

    def found(end, how):
        less, more = differ[end or near]
        return dict(end=end, how=how, near=near, less=less, more=more)

    for end, bonds in rx.bonds.items():
        if have == bonds:
            return found(end, "same")
    for end, bonds in rx.bonds.items():
        if molecules(have, rx.symbols) == molecules(bonds, rx.symbols):
            return found(end, "swapped")
    ends = dict(reactant=(rx.bonds["reactant"], rx.bonds["product"]), product=(rx.bonds["product"], rx.bonds["reactant"]))
    for end, (own, other) in ends.items():
        if own < have < own | other:
            return found(end, "leaning")
    return found(None, "other")


def said(side):
    """Where one side ended, in words."""
    if not side["settled"]:
        return "還沒停"
    name = {"reactant": "反應物", "product": "產物"}
    if side["end"]:
        return name[side["end"]] + {"same": "", "swapped": "（換了等價的原子）", "leaning": "（還靠在一起）"}[side["how"]]
    less, more = ("、".join(side[key]) for key in ("less", "more"))
    return f"不是反應物也不是產物，和{name[side['near']]}比" + "，".join(
        text for text in (f"少 {less}" if less else "", f"多 {more}" if more else "") if text)


def verdict(sides):
    """"yes": one side is the reactant and the other the product. "no": both are the same end. "other", "open"."""
    if not all(side["settled"] for side in sides):
        return "open"
    ends = [side["end"] for side in sides]
    return "other" if None in ends else "yes" if set(ends) == {"reactant", "product"} else "no"


# --- are two structures the same? --------------------------------------------------------------------

def view(rx, x):
    """What each heavy atom, and each hydrogen that moves in the reaction, sees: its distances to the others, sorted."""
    at = np.array([i for group in rx.groups for i in group])
    p = np.reshape(np.asarray(x, float), (-1, 3))[at]
    return np.sort(np.linalg.norm(p[:, None] - p[None], axis=-1), axis=1)


def apart(rx, x, y):
    """How different two structures are, in A, from what their atoms see. x and y can be structures or view()s of them.

    Equivalent atoms that have changed places do not matter, and neither does a mirror image, which has the same energy.
    """
    a, b = (np.asarray(q, float) if np.ndim(q) == 2 and np.shape(q)[1] != 3 else view(rx, q) for q in (x, y))
    total, first = 0.0, 0
    for group in rx.groups:
        rows, first = slice(first, first + len(group)), first + len(group)
        cost = ((a[rows][:, None] - b[rows][None]) ** 2).sum(-1)
        total += cost[linear_sum_assignment(cost)].sum()
    return float(np.sqrt(total / a.size))


def lengths(rx, x):
    """The bonds that change, in A."""
    return stretch(np.asarray(x, float).reshape(-1), rx.changing)[0].tolist()
