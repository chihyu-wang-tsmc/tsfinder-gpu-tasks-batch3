"""三個反應的資料：反應式從 tsfinder 讀，起點的結構在 start/。不用顯示卡。

長度是 Å，能量是 Ha。原子的編號照反應式，從 1 開始。
"""
import json
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
NAMES = {"rxn7": "rxn7_dehydro_54", "rxn6": "rxn6_cage_sin_75", "rxn5": "rxn5_ring6_sin_84"}     # the smallest first
RADIUS = {"H": 0.31, "C": 0.76, "N": 0.71, "O": 0.66, "Si": 1.11, "Cl": 1.02}   # A; the same as in tsfind.reactions
BONDED = 1.25                                   # times the summed radii; closer than that counts as a bond
ACROSS = 1.10                                   # the same for two atoms on the same third one
# The amino groups of rxn5 can point to either side of its ring of six: (Si, ring atom before it, ring atom after it, N,
# methyl C), the silicon that reacts first. The SMILES does not say which side; the project's structure does.
RING = {"rxn5": ((9, 8, 16, 27, 10), (17, 16, 24, 19, 18), (6, 24, 8, 3, 7))}


def bonded(symbols, x, factor=BONDED):
    """Every pair of atoms (numbers from 1) that is close enough for a bond."""
    p, r = np.reshape(np.asarray(x, float), (-1, 3)), np.array([RADIUS[s] for s in symbols])
    d = np.linalg.norm(p[:, None] - p[None], axis=-1)
    close = np.triu(d < factor * (r[:, None] + r[None]), 1)
    return {frozenset((int(i) + 1, int(j) + 1)) for i, j in zip(*np.nonzero(close))}


def neighbours(n, bonds):
    around = {i: [] for i in range(1, n + 1)}
    for i, j in map(sorted, bonds):
        around[i].append(j)
        around[j].append(i)
    return around


def kinds(symbols, bonds):
    """A number for every atom, the same one for atoms that these bonds cannot tell apart."""
    around, kind = neighbours(len(symbols), bonds), dict(enumerate(symbols, 1))
    for _ in symbols:
        kind = {i: hash((kind[i], tuple(sorted(hash(kind[j]) for j in around[i])))) for i in kind}
    return kind


class Molecule:
    """What the relaxation has to know: the elements, the stiff distances and, for a reaction, the bonds that change."""

    def __init__(self, symbols, bonds, breaking=(), forming=()):
        self.symbols, self.changing, self.breaks = list(symbols), np.array([*breaking, *forming], int) - 1, len(breaking)
        self.all_bonds = bonds = set(map(frozenset, bonds))
        near = bonds | {a ^ b for a in bonds for b in bonds if len(a & b) == 1}
        self.stiff = np.array(sorted(map(sorted, near)), int).reshape(-1, 2) - 1    # bonded, or bonded to the same atom
        # Atoms that say what shape this is, in groups that may change places among themselves.
        kind, moving = kinds(symbols, bonds), {int(i) + 1 for pair in self.changing for i in pair}
        self.groups = {}
        for i, s in enumerate(symbols, 1):
            if s != "H" or i in moving:
                self.groups.setdefault(kind[i], []).append(i - 1)
        self.groups = list(self.groups.values())

    def bonded(self, x):
        return bonded(self.symbols, x)


class Reaction(Molecule):
    """One of the three reactions, from tsfinder's own reader of the mapped SMILES."""

    def __init__(self, short):
        from tsfind.reactions import REPO_ROOT, _bond_map, reaction_from_smiles

        self.short, self.name = short, NAMES[short]
        path = REPO_ROOT / "data" / "vendor_reactions" / "vendor_reactions.json"
        self.smiles = "".join(json.loads(path.read_text(encoding="utf-8"))["reactions"][self.name]["smiles"].split())
        rx, sides = reaction_from_smiles(self.name, self.smiles), self.smiles.split(">>")
        self.breaking, self.forming = ([tuple(sorted(pair)) for pair in pairs] for pairs in (rx.breaking, rx.forming))
        self.bonds = {end: set(map(frozenset, _bond_map(side)[0])) for end, side in zip(("reactant", "product"), sides)}
        super().__init__(rx.symbols, self.bonds["reactant"] | self.bonds["product"], self.breaking, self.forming)
        self.labels, stay = [self.label(pair) for pair in self.breaking + self.forming], self.bonds["reactant"] & self.bonds["product"]
        self.across = {a ^ b for a in stay for b in stay if len(a & b) == 1} - self.bonds["reactant"] - self.bonds["product"]
        # The two molecules of the reactant side, the large one first, as (SMILES, numbers of its atoms).
        parts = [(part, sorted(int(n) for n in re.findall(r"\[[^\]]*:(\d+)\]", part))) for part in sides[0].split(".")]
        self.parts = sorted(parts, key=lambda part: -len(part[1]))

    def bonded(self, x):
        """The bonds in x. Two atoms on the same third one have to be closer than others to count, because a ring of four
        atoms holds them almost as near to each other as a bond would."""
        return bonded(self.symbols, x) - (self.across - bonded(self.symbols, x, ACROSS))

    def label(self, pair):
        return "-".join(f"{self.symbols[i - 1]}{i}" for i in sorted(pair))

    def scale(self, pair):
        """The length of a bond between these two atoms, from their radii."""
        return sum(RADIUS[self.symbols[i - 1]] for i in pair)

    def alone(self):
        """The large molecule of the reactant side by itself: (Molecule, its SMILES, the numbers of its atoms)."""
        smiles, numbers = self.parts[0]
        new = {n: k for k, n in enumerate(numbers, 1)}
        inside = [[new[i] for i in pair] for pair in self.bonds["reactant"] if set(pair) <= set(numbers)]
        return Molecule([self.symbols[n - 1] for n in numbers], inside), smiles, numbers

    def isomer(self, x, numbers=None):
        """How many of the other two amino groups are on the same side of the ring as the one that reacts: 0, 1 or 2.

        None for a reaction that has no such ring. `numbers` are the atoms in x if it is not the whole reaction.
        """
        if self.short not in RING:
            return None
        p = np.full((len(self.symbols) + 1, 3), np.nan)
        p[list(numbers or range(1, len(self.symbols) + 1))] = np.reshape(np.asarray(x, float), (-1, 3))
        up = [float((p[n] - p[c]) @ np.cross(p[before] - p[si], p[after] - p[si])) > 0 for si, before, after, n, c in RING[self.short]]
        return sum(side == up[0] for side in up[1:])


def start(name):
    """(symbols, x, first line) of a structure in start/."""
    lines = (HERE / "start" / f"{name}.xyz").read_text(encoding="utf-8").split("\n")
    rows = [line.split() for line in lines[2:2 + int(lines[0])]]
    return [row[0] for row in rows], np.array([[float(v) for v in row[1:4]] for row in rows]).reshape(-1), lines[1]


def xyz(symbols, x, title):
    return f"{len(symbols)}\n{title}\n" + "".join(
        f"{s:2s} {a[0]:14.8f} {a[1]:14.8f} {a[2]:14.8f}\n" for s, a in zip(symbols, np.reshape(x, (-1, 3))))


def known():
    return json.loads((HERE / "known.json").read_text(encoding="utf-8"))
