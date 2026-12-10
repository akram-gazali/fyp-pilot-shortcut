"""CLEVR / CoGenT adapter (Stage 8c, DEV / PILOT ONLY; PROTOCOL.md "Stage 8c"). Pure Python, CPU-testable.

* `RangeFile` + `open_remote_zip`: read single members of the official CoGenT zip over HTTP range requests (the zip is 24.7 GB; only
  the JSONs and the sampled images are fetched). Every fetched file is recorded with URL, size and SHA-256.
* `execute`: an exact executor for CLEVR functional programs over scene graphs. It is the "exact provider": it reproduces the dataset
  answer, and it also runs the evaluator-only what-if programs (one filter dropped), exactly as the synthetic cx / cs rules do.
* Question families are defined by program STRUCTURE (fixed in the protocol before any model run); only yes/no families are used so the
  existing single-token choice scoring applies unchanged.
Nothing here trains or selects; the what-if labels are evaluator-only."""
import hashlib
import io
import json
import random
import urllib.request
import zipfile

URL = "https://dl.fbaipublicfiles.com/clevr/CLEVR_CoGenT_v1.0.zip"
ROOT_DIR = "CLEVR_CoGenT_v1.0"
FILTERS = {"filter_size": "size", "filter_color": "color", "filter_material": "material", "filter_shape": "shape"}
SIMPLE = set(FILTERS) | {"scene", "count", "exist", "greater_than", "less_than", "equal_integer"}
FAMILIES = ["exist_f2", "cmp_L1_R1", "cmp_L2_R1", "cmp_L1_R2", "cmp_L2_R2", "eq_compound"]
BANNER = "DEV / PILOT ONLY - NOT RESULTS (Stage 8c CLEVR CoGenT frozen-headroom check)"


# ----------------------------------------------------------------------------- remote zip
class RangeFile(io.RawIOBase):
    """Read-only seekable file over HTTP range requests (what zipfile needs)."""
    def __init__(self, url, timeout=120):
        self.url, self.timeout, self.pos, self.bytes_read, self.calls = url, timeout, 0, 0, 0
        r = urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=timeout)
        if r.headers.get("Accept-Ranges") != "bytes":
            raise RuntimeError(f"{url} does not support range requests")
        self.size = int(r.headers["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0 or self.pos + n > self.size:
            n = self.size - self.pos
        if n <= 0:
            return b""
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{self.pos + n - 1}"})
        data = urllib.request.urlopen(req, timeout=self.timeout).read()
        self.pos += len(data)
        self.bytes_read += len(data)
        self.calls += 1
        return data

    def readinto(self, b):
        d = self.read(len(b))
        b[:len(d)] = d
        return len(d)


def open_remote_zip(url=URL):
    f = RangeFile(url)
    return zipfile.ZipFile(f), f


def fetch_member(z, name, dest, manifest, url=URL):
    """Extract one member to `dest` (skipped if already there with the recorded hash); append url, size, sha256 to `manifest`."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    data = z.read(name)
    dest.write_bytes(data)
    manifest.append({"member": name, "url": url, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
    return dest


# ----------------------------------------------------------------------------- executor
def _attr(obj_filter, scene, objs):
    key, val = obj_filter
    return {i for i in objs if scene["objects"][i][key] == val}


def execute(program, scene, skip=None):
    """Run a CLEVR program on a scene graph -> answer string ('yes'/'no' or a number). `skip`: set of node indices to bypass
    (a filter node is replaced by its input), which is how the what-if programs are made."""
    skip = skip or set()
    out = []
    for i, node in enumerate(program):
        f, ins, vals = node["function"], node["inputs"], node.get("value_inputs", [])
        a = [out[j] for j in ins]
        if f == "scene":
            r = set(range(len(scene["objects"])))
        elif f in FILTERS:
            r = a[0] if i in skip else _attr((FILTERS[f], vals[0]), scene, a[0])
        elif f == "unique":
            if len(a[0]) != 1:
                raise ValueError("unique on a set of size != 1")
            r = next(iter(a[0]))
        elif f == "relate":
            r = set(scene["relationships"][vals[0]][a[0]])
        elif f.startswith("same_"):
            k = f[5:]
            r = {j for j in range(len(scene["objects"])) if j != a[0] and scene["objects"][j][k] == scene["objects"][a[0]][k]}
        elif f == "union":
            r = a[0] | a[1]
        elif f == "intersect":
            r = a[0] & a[1]
        elif f == "count":
            r = len(a[0])
        elif f == "exist":
            r = len(a[0]) > 0
        elif f == "equal_integer":
            r = a[0] == a[1]
        elif f == "less_than":
            r = a[0] < a[1]
        elif f == "greater_than":
            r = a[0] > a[1]
        elif f.startswith("query_"):
            r = scene["objects"][a[0]][f[6:]]
        elif f.startswith("equal_") and f != "equal_integer":
            r = a[0] == a[1]
        else:
            raise ValueError(f"unsupported function {f}")
        out.append(r)
    r = out[-1]
    return "yes" if r is True else "no" if r is False else str(r)


# ----------------------------------------------------------------------------- families
def _chain(program, idx):
    """Filter nodes (in order) feeding node idx back to `scene`; None if the branch is not a plain filter chain."""
    nodes = []
    j = idx
    while True:
        n = program[j]
        if n["function"] == "scene":
            return nodes[::-1]
        if n["function"] not in FILTERS or len(n["inputs"]) != 1:
            return None
        nodes.append(j)
        j = n["inputs"][0]


def structure(program):
    """-> (family or None, branches) where branches = list of filter-node-index lists, in program input order. Plain-filter programs only."""
    if any(n["function"] not in SIMPLE for n in program):
        return None, []
    root = program[-1]
    f = root["function"]
    if f == "exist":
        ch = _chain(program, root["inputs"][0])
        return ("exist_f2" if ch is not None and len(ch) >= 2 else None), ([ch] if ch is not None else [])
    if f in ("greater_than", "less_than", "equal_integer"):
        br = []
        for j in root["inputs"]:
            if program[j]["function"] != "count":
                return None, []
            ch = _chain(program, program[j]["inputs"][0])
            if ch is None:
                return None, []
            br.append(ch)
        if len(br) != 2:
            return None, []
        n1, n2 = len(br[0]), len(br[1])
        if f == "equal_integer":
            return ("eq_compound" if max(n1, n2) >= 2 else None), br
        if min(n1, n2) < 1:
            return None, []
        return f"cmp_L{min(n1, 2)}_R{min(n2, 2)}", br
    return None, []


def what_if(program, scene, intended):
    """Evaluator-only. Every filter node of every branch is dropped one at a time. -> list of dicts {node, attribute, answer, differs}."""
    fam, branches = structure(program)
    rules = []
    for br in branches:
        for j in br:
            ans = execute(program, scene, skip={j})
            rules.append({"node": j, "attribute": FILTERS[program[j]["function"]], "answer": ans, "differs": ans != intended})
    return rules


def all_items(questions, scenes, split):
    """Every question of a candidate family, with the executor check (executor answer == dataset answer) and the what-if conflict label.
    -> (items, report)."""
    items, mism, n_seen = [], 0, 0
    for q in questions:
        fam, _ = structure(q["program"])
        if fam is None:
            continue
        n_seen += 1
        sc = scenes[q["image_index"]]
        truth = str(q["answer"]) if not isinstance(q["answer"], bool) else ("yes" if q["answer"] else "no")
        if execute(q["program"], sc) != truth:
            mism += 1
            continue
        rules = what_if(q["program"], sc, truth)
        items.append({"key": f"{split}_{q['question_index']}", "image_filename": q["image_filename"], "question": q["question"],
                      "template": f"clevr_{fam}", "family": fam, "truth": truth, "split": split, "image_index": q["image_index"],
                      "what_if_rules": rules, "conflict": any(r["differs"] for r in rules)})
    avail = {f: {"all": sum(i["family"] == f for i in items), "conflict": sum(i["family"] == f and i["conflict"] for i in items)} for f in FAMILIES}
    return items, {"split": split, "family_questions": n_seen, "executor_mismatch": mism, "items": len(items), "available_by_family": avail}


def sample_items(items, caps, seed):
    """Seeded per-family sample: up to caps['conflict'] conflict items and caps['non_conflict'] non-conflict items of each family.
    Plain accuracy on this sample is therefore stratified, not representative; conflict accuracy is what the rule uses."""
    rng, out = random.Random(seed), []
    for f in FAMILIES:
        for flag, cap in ((True, caps["conflict"]), (False, caps["non_conflict"])):
            pool = sorted((i for i in items if i["family"] == f and i["conflict"] == flag), key=lambda i: i["key"])
            out += rng.sample(pool, min(cap, len(pool)))
    return sorted(out, key=lambda i: i["key"])


def family_report(items, norm, rule, qualify_split=None):
    """Per (split, family): frozen plain accuracy, conflict accuracy, accuracy by intended answer on non-conflict items, share of 'yes' predictions,
    and (for the held-out split) the qualification flag of the rule fixed before the run. Every family is reported whether or not it qualifies."""
    rows = []
    splits = sorted({i["split"] for i in items})
    for sp in splits:
        for f in FAMILIES:
            its = [i for i in items if i["split"] == sp and i["family"] == f]
            conf = [i for i in its if i["conflict"]]
            pct = lambda xs: None if not xs else round(100.0 * sum(norm.get(i["key"]) == i["truth"] for i in xs) / len(xs), 2)
            row = {"split": sp, "family": f, "n_items": len(its), "n_conflict": len(conf), "plain_pct": pct(its), "conflict_pct": pct(conf),
                   "non_conflict_yes_pct": pct([i for i in its if not i["conflict"] and i["truth"] == "yes"]),
                   "non_conflict_no_pct": pct([i for i in its if not i["conflict"] and i["truth"] == "no"]),
                   "conflict_intended": {a: sum(i["truth"] == a for i in conf) for a in ("yes", "no")},
                   "pred_yes_share": None if not its else round(sum(norm.get(i["key"]) == "yes" for i in its) / len(its), 3)}
            if sp == qualify_split:
                row["qualifies"] = bool(row["conflict_pct"] is not None and row["conflict_pct"] <= rule["max_conflict_pct"]
                                        and row["n_conflict"] >= rule["min_conflict_items"])
            rows.append(row)
    return rows
