"""第三批：找 rxn5、rxn6、rxn7 三個大分子反應的過渡態。先用 AI 模型找，再用 DFT 精修和確認。

在 tsfinder 資料夾裡執行，KIT 是這個檔案所在的資料夾：

    python KIT/batch3.py check      核對檔案，列出看得到的顯示卡。幾秒鐘，不做計算
    python KIT/batch3.py model      用 eSEN 和 UMA 找過渡態，用上這台機器所有的卡
    python KIT/batch3.py dft        用 DFT 精修，用上這台機器所有的卡。和 model 用不同的 Python 環境
    python KIT/batch3.py show       把全部結果印在一個畫面，隨時可以看

每張卡自己領工作，做完再領。只要看得到同一個 out/，可以在好幾台機器上執行同一行，也可以中途再加卡。
中斷了就再執行同一行，算過的不會重算。結果存在這個檔案旁邊的 out/，請不要上傳。
"""
import argparse
import hashlib
import logging
import os
import sys
import time
import unicodedata
import warnings
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")    # the model files are on this machine; do not look for them on the net
warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)                # fairchem says something harmless each time it loads UMA

import numpy as np

try:
    import tsfind  # noqa: F401
except ImportError:
    sys.path.insert(0, os.getcwd())

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from jobs import Claim, Job, Worker, cards, launch, read  # noqa: E402
from reactions import NAMES, Reaction, start  # noqa: E402
from saddle import EV, KCAL, frequencies, landing, largest_force, lengths  # noqa: E402

STATES = {"pass": "通過", "fail": "不通過", "unclear": "沒有結論", "open": "還沒算完", "higher": "比較高，沒有再查"}
FREE = 0.6                                      # of a card's memory; with less, somebody else is using it
SAME = 1e-6                                     # between a number on the screen and the same one worked out again


# --- the steps ------------------------------------------------------------------------------------------

def step_check(a):
    """Files only: the reactions, the structures to start from, and which cards there are."""
    from on_dft import NEEDS
    from on_model import Search

    wrong = 0
    for short in a.only:
        s = Search(a.out, short, None)
        rx, ok = s.rx, []
        symbols, x, _ = start(f"{short}_reactant")
        ok.append(symbols == rx.symbols and landing(rx, x)["how"] == "same" and landing(rx, x)["end"] == "reactant")
        symbols, x, _ = start(f"{short}_large")
        ok.append(symbols == s.alone.symbols and s.right_alone(x))
        for extra in dict(rxn6=["rxn6_seed"], rxn7=["rxn7_ts"]).get(short, []):
            ok.append(start(extra)[0] == rx.symbols)
        wrong += not all(ok)
        print(f"{short}  {rx.name}  {len(rx.symbols)} 個原子  斷 {'、'.join(rx.labels[:rx.breaks])}  生 {'、'.join(rx.labels[rx.breaks:])}  "
              f"DFT 要 {NEEDS[short]} GB 以上的卡  {'相符' if all(ok) else '不符'}")
    print("起點的結構和反應式" + ("都相符" if not wrong else f"有 {wrong} 個不符，請先停下來告訴我們") + f"。任務包 {fingerprint()}")
    found = cards(a.cards)
    print(f"看得到 {len(found)} 張顯示卡" + (f"（{'、'.join(found[:16])}{'…' if len(found) > 16 else ''}）" if found else "。沒有顯示卡不能往下算"))
    return 1 if wrong or not found else 0


def once(a, name, run, plan):
    """The plan of a step, behind a comparison with our numbers: nothing else begins before that agrees."""
    first = Job(f"{name}.check", a.out / name / "check.json", run)
    return lambda over: plan(over) if first.done else [first]


def model_plan(a):
    import on_model

    searches = [on_model.Search(a.out, short, a.device) for short in a.only]
    return once(a, "model", lambda note: dict(on_model.check(a.device, note), **versions("torch", "fairchem-core")),
                lambda over: [job for s in searches for group in s.plan(over) for job in group])


def dft_plan(a):
    import on_dft

    todo = [on_dft.Certify(a.out, short, a.split) for short in a.only]
    return once(a, "dft", lambda note: dict(on_dft.check(a.out, note), gpu=on_dft.card()[2], **versions("pyscf", "gpu4pyscf-cuda12x", "gpu4pyscf")),
                lambda over: [job for c in todo for group in c.plan(over) for job in group])


def model_worker(a):
    from on_model import free_memory

    return Worker(a.out, "model", model_plan(a), tidy=free_memory).run()


def dft_worker(a):
    import on_dft

    total, free, _ = on_dft.card()
    gb = 1e9 if a.any_card else total
    worker = Worker(a.out, "dft", dft_plan(a), gb, spare=on_dft.Helper(a.out, gb), tidy=on_dft.let_go)
    if free < FREE * total and not a.any_card:
        worker.say(f"這張卡的 {total:.0f} GB 只剩 {free:.0f} GB，有別人在用，先不用它")
        return 0
    return worker.run()


def fingerprint():
    """Seven characters that change with any file of this kit: the screen then says which version it was, and whether it
    is still as we sent it."""
    files = sorted([*HERE.glob("*.py"), HERE / "known.json", *(HERE / "start").glob("*.xyz")], key=lambda path: path.name)
    return hashlib.sha1(b"".join(path.read_bytes().replace(b"\r\n", b"\n") for path in files)).hexdigest()[:7]


def versions(*names):
    from importlib.metadata import PackageNotFoundError, version

    found = {}
    for name in names:
        try:
            found[name] = version(name)
        except PackageNotFoundError:
            pass
    return dict(versions=found)


def step_model(a):
    return on_cards(a, model_worker, model_plan, ("torch", "fairchem.core", "rdkit"), "--with fairchem-core==2.21.0 --with rdkit")


def step_dft(a):
    waiting = [short for short in a.only if not (a.out / "model" / short / "pick.json").exists()]
    if len(waiting) == len(a.only):
        print("model 還沒有挑出要交給 DFT 的過渡態。請先執行 model")
        return 1
    if waiting and not a.one:
        print(f"{'、'.join(waiting)} 的 model 還沒做完，先算其他的。做完以後再執行一次這一行")
    return on_cards(a, dft_worker, dft_plan, ("cupy", "gpu4pyscf"), "--extra gpu")


def on_cards(a, worker, plan, needs, how):
    """Run `worker` on every card, each in a process of its own."""
    if a.one:
        return 1 if worker(a) else 0
    import importlib.util

    if lacking := [name for name in needs if importlib.util.find_spec(name.split(".")[0]) is None]:
        print(f"這個 Python 沒有 {'、'.join(lacking)}。請用 README 裡這一步的那一行，裡面有 {how}")
        return 1
    which = cards(a.cards)
    if not which:
        print("看不到顯示卡。要指定的話，請加上 --cards 0,1,2")
        return 1
    print(f"用 {len(which)} 張卡。每個工作的細節在 out/log/，隨時可以用 show 看結果", flush=True)
    launch(sys.argv, which)
    wrong, left = failures(a.out, a.step), [job.name for job in plan(a)(lambda job: job.done) if not job.done]

    def some(names):
        return f"{len(names)} 個工作（{'、'.join(names[:6])}{'…' if len(names) > 6 else ''}）"

    if wrong:
        print(f"有 {some(wrong)}沒算成。請再執行同一行，只會重算這幾個；還是一樣就執行 show，把畫面告訴我們")
    elif left:
        print(f"還有 {some(left)}沒做完。別台機器還在算的話等它就好，不然請再執行同一行，會接著算")
    else:
        print("這一步算完了。" + ("接著執行 dft" if a.step == "model" else "請執行 show，把畫面拍給我們"))
    return 1 if wrong or left else 0


def failures(out, step):
    """The jobs of this step that went wrong the last time they were tried."""
    return sorted(path.stem for path in (out / "failed" / step).glob("*.json"))


# --- one screen --------------------------------------------------------------------------------------------

def width(text):
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)


def row(form, *cells):
    """One line of a table. `form` has the width of every column, a Chinese character being two wide; negative: to the right."""
    out = []
    for text, wide in zip(cells, form):
        gap = " " * (abs(wide) - width(text))
        out.append(text + gap if wide > 0 else gap + text)
    print("  ".join(out).rstrip())


def number(v, digits=3):
    return "" if v is None else f"{round(v, digits) + 0.0:.{digits}f}"         # + 0.0 turns -0.0 into 0.0


def ends(sides):
    """Where both sides lead in a few words, the reactant first."""
    def word(side):
        if not side:
            return "還沒算"
        if not side["settled"]:
            return "沒停"
        if not side["end"]:
            return "別的東西"
        return {"reactant": "反應物", "product": "產物"}[side["end"]] + {"same": "", "swapped": "(換位)", "leaning": "(相連)"}[side["how"]]

    order = {"reactant": 0, "product": 2}
    return "、".join(word(side) for side in sorted(sides, key=lambda s: order.get(s.get("end"), 1)))


def show_model(a, silanol):
    """What the models have found. Returns {reaction: line for the conclusion} where they have found nothing."""
    from on_model import REACTANT_SHARES, Search

    form, nothing = (6, -6, -8, -8, -8, -14, -8, -10, -10, -12, 40), {}
    print("\n一、AI 模型找到的山口。能障是 eV，從分開的反應物算起")
    row(form, "反應", "隨機畫", "爬了幾個", "不同的", "兩側接對", "最低的找到幾次", "交給 DFT", "eSEN 最低", "UMA 最低", "專案的候選", "備註")
    for short in a.only:
        s = Search(a.out, short, None)
        passes, good, pick, large = s.passes(), s.connecting(), s.found("pick"), s.found("large").get("found", [])
        drawn = sum(read(path).get("drawn", 0) for kind in ("draw", "near") for path in s.folder.glob(f"{kind}.*.json"))
        uma = [q["e"] for q in map(read, s.folder.glob("uma.*.json")) if q["settled"] and q["n_negative"] == 1]

        def barrier(e, key):
            return (e - min(p[key] for p in large) - silanol[key]) * EV if e is not None and large and silanol else None

        old = passes.get("pass.project.1")
        while old and old.get("same") in passes:
            old = passes[old["same"]]
        remark = [] if pick else ["還沒做完"]
        lowest = sorted(q["found"][0]["e"] for share in range(1, REACTANT_SHARES + 1) if (q := s.found(f"large.{share}")).get("found"))
        if len(lowest) > 1:
            remark.append(f"大的反應物，最低的兩次差 {(lowest[1] - lowest[0]) * EV:.3f}")
        if old and old.get("verdict") != "yes":
            remark.append(f"專案的候選{old.get('said') or '沒有接對'}")
        if pick and not good:
            nothing[short] = f"爬了 {len(passes)} 個，沒有一個兩側接對，模型沒有找到過渡態"
        row(form, short, str(drawn), str(len(passes)), str(sum("same" not in q for q in passes.values())), str(len(good)),
            str(s.times(good[0][0])) if good else "", str(pick["first"]) if pick else "", number(barrier(good[0][1]["e"] if good else None, "esen")),
            number(barrier(min(uma, default=None), "uma")), number(barrier(old["e"], "esen")) if old and "e" in old else "", "；".join(remark))
    return nothing


def show_dft(a, silanol):
    """The transition states with DFT. Returns {reaction: line for the conclusion}, and what did not agree when worked out again."""
    from on_dft import Certify

    lines, wrong, checked, rows, others, cost = {}, [], 0, [], [], []
    for short in a.only:
        c = Certify(a.out, short)
        if not c.picked:
            continue
        low = {kind: min((c.energy(kind, k) for k in c.order(kind)), default=None) for kind in ("large", "complex")}
        apart_, together = low["large"] is not None and silanol and low["large"] + silanol, low["complex"]
        for k in c.passes():
            rough, q = c.found(f"ts{k}"), c.found(f"ts{k}.exact")
            now, sides = q or rough, [c.found(f"ts{k}.side{i}") for i in (1, 2)]
            if not now:
                rows.append((short, f"{short} ts{k}", "還沒算"))
                continue
            state, why = c.state(k)
            seen = q.get("open") or {}
            gap = (seen["closed"] - seen["open"]) * EV if "open" in seen else None
            rows.append((short, f"{short} ts{k}", f"{now['e']:.6f}", number(apart_ and (now["e"] - apart_) * EV), number(together and (now["e"] - together) * EV),
                         f"{now['fmax']:.5f}", number(q.get("left"), 4), str(q.get("n_negative", "")), f"{q['cm'][0]:.0f}" if q else "",
                         ends(sides) if q and q["n_negative"] == 1 else "", "" if not q else "沒算成" if gap is None else f"低 {gap:.3f}" if gap > 0.001 else "一樣",
                         " ".join(f"{d:.3f}" for d in now["lengths"]), STATES[state] + (f"：{why}" if why else "")))
            checked += 1
            wrong += again(c, k, now, q, sides)
        lines[short] = conclude(c, apart_, together)
        text = []
        for kind, name in (("large", "大"), ("complex", "靠")):
            for k in c.order(kind):
                q, exact = c.found(f"{kind}{k}"), c.found(f"{kind}{k}.exact")
                now = exact or q
                text.append(f"{name}{k} {now['e']:.6f}（受力 {now['fmax']:.5f}" + (f"，虛頻 {exact['n_negative']} 個" if exact else "") + "）")
            text += [f"{name}{k} 變成別的東西了，不算" for k in range(1, len(c.picked[kind]) + 1) if c.found(f"{kind}{k}") and k not in c.order(kind)]
        others.append(f"{short}　" + ("；".join(text) or "還沒算"))
        cost.append(spent(c, short))
    if not rows:
        return lines, wrong, checked
    labels = {short: "、".join(Reaction(short).labels) for short in a.only}
    form = (8, -12, -7, -7, -7, -6, 4, -5, 24, 6, 23, 1)
    print("\n二、DFT 的過渡態。能障是 eV：A 從分開的反應物算起，B 從靠在一起的反應物算起，都用最低的那個構形")
    for short in a.only:
        mine = [cells[1:] for cells in rows if cells[0] == short]
        if mine:
            print(f"{short}　四根鍵依序是 {labels[short]}")
            row(form, "", "能量 Ha", "能障 A", "能障 B", "受力", "還能低", "虛頻", "cm-1", "往兩側滑下去", "不成對", "四根鍵 Å", "判定")
            for cells in mine:
                row(form, *cells)
    print("\n三、反應物的能量 Ha。大的是分開的大反應物，靠是兩個反應物靠在一起" + (f"；三甲基矽醇 {silanol:.6f}" if silanol else ""))
    for text in others:
        print(text)
    print("\n四、花的時間，每個工作各自的時間加起來")
    for text in cost:
        print(text)
    return lines, wrong, checked


def spent(c, short):
    """How long this molecule took on their cards: worth knowing before the next batch."""
    model, dft = ([read(path) for path in folder.glob("*.json")] for folder in (c.model.folder, c.folder))
    done = [q["cost"] for q in dft if "cost" in q]
    n, s = sum(q["gradients"] for q in done), sum(q["gradient_s"] for q in done)
    m, t = sum(q["hessians"] for q in done), sum(q["hessian_s"] for q in done)
    text = [f"{name} {len(jobs)} 個工作共 {sum(q.get('minutes', 0) for q in jobs) / 60:.1f} 小時" for name, jobs in (("模型", model), ("DFT", dft)) if jobs]
    if n:
        text.append(f"受力 {n} 次、一次 {s / n:.0f} 秒")
    if m:
        text.append(f"曲率 {m} 次、一次 {t / m / 60:.0f} 分鐘、最多 {max(q['hessian_GB'] for q in done):.0f} GB")
    return f"{short}　{'；'.join(text)}"


def again(c, k, now, q, sides):
    """The numbers of this transition state once more, from what DFT has stored. A text for each that is different."""
    from on_dft import Surface

    x, pes, wrong = np.array(now["x"]), Surface(c.rx.symbols, c.out, c.short), []
    g = pes.known("gradient", x)
    if g is None or abs(float(g["e"]) - now["e"]) > SAME or abs(largest_force(g["g"]) - now["fmax"]) > SAME:
        wrong.append("能量或受力")
    if np.abs(np.subtract(lengths(c.rx, x), now["lengths"])).max() > SAME:
        wrong.append("鍵長")
    if q:
        H = pes.known("hessian", x)
        cm = frequencies(H["H"], x, c.rx.symbols) if H is not None else None
        if cm is None or int((cm < 0).sum()) != q["n_negative"] or abs(cm[0] - q["cm"][0]) > 0.01:
            wrong.append("虛頻")
    for s in sides:
        if s:
            where, g = landing(c.rx, s["x"]), pes.known("gradient", np.array(s["x"]))
            if (where["end"], where["how"]) != (s["end"], s["how"]) or g is None or abs(float(g["e"]) - s["e"]) > SAME or s["e"] >= now["e"] and s["settled"]:
                wrong.append("兩側")
    return [f"{c.short} ts{k} 的{text}" for text in wrong]


def conclude(c, apart_, together):
    """The line for one reaction: the lowest transition state that passed, and what lies lower but did not get that far."""
    order = c.order("ts")
    state = {k: c.state(k) for k in order}
    good = next((k for k in order if state[k][0] == "pass"), None)
    if good is None:
        return "DFT 還沒開始" if not order else "還沒有通過的過渡態" + (
            "，還沒算完" if any(s == "open" for s, _ in state.values()) else "：" + "、".join(f"ts{k} {STATES[state[k][0]]}（{state[k][1]}）" for k in order))
    q = c.found(f"ts{good}.exact")
    text = f"ts{good} 通過，{q['cm'][0]:.0f} cm-1"
    if apart_:
        text += f"，從分開的反應物算是 {(q['e'] - apart_) * EV:.3f} eV（{(q['e'] - apart_) * KCAL:.1f} kcal/mol）"
    if together:
        text += f"，從靠在一起的反應物算是 {(q['e'] - together) * EV:.3f} eV"
    if not (apart_ and together):
        text += "；反應物還沒算完"
    seen = q.get("open") or {}
    if "open" in seen and (seen["closed"] - seen["open"]) * EV > 0.01:
        text += f"；電子不成對會低 {(seen['closed'] - seen['open']) * EV:.2f} eV，這個能障偏高"
    lower = [f"ts{k} 低 {(q['e'] - c.energy('ts', k)) * EV:.3f} eV，{STATES[state[k][0]]}（{state[k][1]}）" for k in order[:order.index(good)]]
    if waiting := [f"ts{k}" for k in c.passes() if k not in order]:
        lower.append(f"{'、'.join(waiting)} 還沒算，可能更低")
    return text + "".join(f"；{text}" for text in lower)


def step_show(a):
    model, dft = read(a.out / "model" / "check.json"), read(a.out / "dft" / "check.json")
    same = ["eSEN 和 UMA 相符" if model else "模型還沒核對", f"DFT 相符（最多差 {max(abs(q['off']) for q in (dft['silanol'], dft['rxn7_ts'])) * 1000:.2f} meV）" if dft else "DFT 還沒核對"]
    had = {**model.get("versions", {}), **dft.get("versions", {})}
    print(f"tsfinder 第三批　{time.strftime('%m-%d %H:%M')}　任務包 {fingerprint()}　{'、'.join(same)}")
    if had:
        print("、".join(f"{k} {v}" for k, v in had.items()) + (f"、{dft['gpu']}" if dft else ""))
    nothing = show_model(a, model.get("silanol"))
    lines, wrong, checked = show_dft(a, dft["silanol"]["e"] if dft else None)
    lines = {short: nothing.get(short) or lines.get(short) or "模型的部分還沒做完" for short in a.only}
    print("\n結論：" + "\n　　　".join(f"{short} {lines[short]}" for short in a.only))
    if checked:
        print(f"從存檔重算 {checked} 個過渡態的能量、受力、鍵長、虛頻和兩側：" + ("都相符" if not wrong else "不符的有 " + "、".join(wrong)))
    busy = sorted(path.stem for step in ("model", "dft") for path in (a.out / "locks" / step).glob("*.lock") if Claim(path).held())
    if busy:
        print(f"正在算 {len(busy)} 個：{'、'.join(busy[:10])}{'…' if len(busy) > 10 else ''}")
    for step in ("model", "dft"):
        for name in failures(a.out, step)[:5]:
            print(f"沒算成：{name}，{read(a.out / 'failed' / step / f'{name}.json')['error']}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="找三個大分子反應的過渡態，說明在檔案開頭")
    ap.add_argument("step", choices=["check", "model", "dft", "show"], help="做哪一步，照這個順序")
    ap.add_argument("--only", nargs="+", choices=list(NAMES), default=list(NAMES), metavar="反應", help="只算這幾個，例如 --only rxn7")
    ap.add_argument("--cards", metavar="0,1,2", help="只用這幾張卡，不給就全部用")
    ap.add_argument("--any-card", action="store_true", help="dft 不管卡的記憶體夠不夠、有沒有別人在用，都用")
    ap.add_argument("--split", action="store_true", help="dft 的曲率一律拆成很多次受力，分給所有的卡；卡很多時可能比較快")
    ap.add_argument("--out", type=Path, default=HERE / "out", help="結果放哪裡，預設是這個檔案旁邊的 out/")
    ap.add_argument("--device", default="cuda", help="model 用的裝置，預設 cuda")
    ap.add_argument("--one", action="store_true", help=argparse.SUPPRESS)       # this process is the worker of one card
    a = ap.parse_args()
    a.out = a.out.resolve()
    try:
        return dict(check=step_check, model=step_model, dft=step_dft, show=step_show)[a.step](a)
    except KeyboardInterrupt:
        print("\n停下來了。再執行同一行會接著算")
        return 130


if __name__ == "__main__":
    sys.exit(main())
