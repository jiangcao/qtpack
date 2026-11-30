"""Delete the code of the release package that its entry points never reach (used by workflows/release_qtxmg.sh).
    python workflows/prune_release.py SRC_PACKAGE_DIR TESTS_DIR ENTRY_MODULE ... [--dry]
Name based and conservative: a function, class or method is kept when its name occurs (as a name, an attribute or a string)
in code that is kept. Roots: the main() of the entry modules (and their __main__ blocks), the module-level statements of the
modules imported from the roots, every name of the tests. Repeated until nothing changes:
  - unreached functions, classes and methods are deleted, and the __main__ blocks of the other modules;
  - imported names that nothing kept uses any more are dropped from their import statements;
  - modules no kept module or test imports are deleted.
Comments and docstrings are kept as they are."""
import ast, os, sys

args = [a for a in sys.argv[1:] if not a.startswith("--")]
dry = "--dry" in sys.argv
pkg, tests, entries = os.path.normpath(args[0]), args[1], set(args[2:])
top = os.path.basename(pkg)


def modules():
    out = {}
    for r, _, fs in os.walk(pkg):
        for f in fs:
            if f.endswith(".py"):
                p = os.path.join(r, f)
                m = (top + "." + os.path.relpath(p, pkg)[:-3].replace(os.sep, ".")).replace(".__init__", "")
                out[m] = p
    return out


def docstrings(node):
    out = set()
    for n in ast.walk(node):
        if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and n.body and isinstance(n.body[0], ast.Expr) \
                and isinstance(n.body[0].value, ast.Constant) and isinstance(n.body[0].value.value, str):
            out.add(id(n.body[0].value))
    return out


def names(node):
    """(plain names, attribute names and identifier strings) used in node."""
    bare, attr, doc = set(), set(), docstrings(node)
    for n in ast.walk(node):
        if isinstance(n, ast.Name):
            bare.add(n.id)
        elif isinstance(n, ast.Attribute):
            attr.add(n.attr)
        elif isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in doc and n.value.isidentifier():
            attr.add(n.value)                                         # getattr(x, "name"), dispatch tables
    return bare, attr


def is_guard(n):
    return isinstance(n, ast.If) and isinstance(n.test, ast.Compare) and isinstance(n.test.left, ast.Name) and n.test.left.id == "__name__"


def imported(node, mod, mods, is_pkg):
    """Modules of the package an import statement loads."""
    out = set()
    if isinstance(node, ast.Import):
        return {a.name for a in node.names if a.name.split(".")[0] == top}
    base = node.module or ""
    if node.level:
        parts = mod.split(".") if is_pkg else mod.split(".")[:-1]
        parts = parts[:len(parts) - node.level + 1]
        base = ".".join(parts + ([base] if base else []))
    if base.split(".")[0] != top:
        return out
    out.add(base)
    for a in node.names:
        if f"{base}.{a.name}" in mods:
            out.add(f"{base}.{a.name}")
    for b in list(out):                                               # parents of a submodule are loaded too
        while "." in b:
            b = b.rsplit(".", 1)[0]
            out.add(b)
    return out


def span(n):
    return (n.decorator_list[0].lineno if getattr(n, "decorator_list", None) else n.lineno), n.end_lineno


def one_pass():
    mods = modules()
    trees = {m: ast.parse(open(p).read()) for m, p in mods.items()}
    test_trees = [ast.parse(open(os.path.join(r, f)).read()) for r, _, fs in os.walk(tests) for f in fs if f.endswith(".py")]
    pk = lambda m: m in mods and mods[m].endswith("__init__.py")
    # imports by name: module -> {local name: (source module, name)}
    def bindings(t, m, is_pkg):
        out = {}
        for n in ast.walk(t):
            if isinstance(n, ast.ImportFrom):
                bs = [b for b in imported(n, m, mods, is_pkg) if b in mods]
                base = (n.module or "") if not n.level else None
                for a in n.names:
                    for b in bs:
                        out.setdefault(a.asname or a.name, set()).add((b, a.name))
        return out
    binds = {m: bindings(t, m, pk(m)) for m, t in trees.items()}
    tbinds = [bindings(t, "tests", False) for t in test_trees]
    defs = []                                                         # (module, node, parent class node or None)
    for m, t in trees.items():
        for n in t.body:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                defs.append((m, n, None))
                if isinstance(n, ast.ClassDef):
                    defs += [(m, b, n) for b in n.body if isinstance(b, (ast.FunctionDef, ast.AsyncFunctionDef))]
    pidx = {id(d[1]): j for j, d in enumerate(defs)}
    want, attrs = set(), set()                                        # (module, top-level name) wanted; attribute names
    live_mods, todo = set(), [e for e in entries if e in mods]

    def use(m, bare, attr, bd):
        attrs.update(attr)
        for x in bare:
            if m is not None:
                want.add((m, x))
            for b, nm in bd.get(x, ()):
                want.add((b, nm))

    for t, bd in zip(test_trees, tbinds):
        for n in ast.walk(t):
            if isinstance(n, (ast.Import, ast.ImportFrom)):
                todo += [x for x in imported(n, "tests", mods, False) if x in mods]
        use(None, *names(t), bd)
    for e in entries:
        if e in trees:
            want.add((e, "main"))
            for n in trees[e].body:
                if is_guard(n):
                    use(e, *names(n), binds[e])
    reached = set()
    while True:
        while todo:                                                   # modules: their module-level code and imports
            m = todo.pop()
            if m in live_mods or m not in mods:
                continue
            live_mods.add(m)
            for n in trees[m].body:
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                if is_guard(n) and m not in entries:
                    continue
                for x in ast.walk(n):                                 # imports, also inside try / if
                    if isinstance(x, (ast.Import, ast.ImportFrom)):
                        todo += [y for y in imported(x, m, mods, pk(m)) if y in mods]
                if not isinstance(n, (ast.Import, ast.ImportFrom)):
                    use(m, *names(n), binds[m])
        grew = False
        for i, (m, n, parent) in enumerate(defs):
            if i in reached or m not in live_mods:
                continue
            if parent is None:
                hit = (m, n.name) in want or (n.name in attrs and n.name != "main")
            else:
                hit = pidx[id(parent)] in reached and (n.name in attrs or (n.name.startswith("__") and n.name.endswith("__")))
            if not hit:
                continue
            reached.add(i)
            grew = True
            if isinstance(n, ast.ClassDef):
                parts = [b for b in n.body if not isinstance(b, (ast.FunctionDef, ast.AsyncFunctionDef))] + n.bases + n.decorator_list + n.keywords
            else:
                parts = [n]
            for b in parts:
                bare, attr = names(b)
                use(m, bare, attr, binds[m])
                for x in ast.walk(b):                                 # function-local imports
                    if isinstance(x, (ast.Import, ast.ImportFrom)):
                        todo += [y for y in imported(x, m, mods, pk(m)) if y in mods]
        if not grew and not todo:
            break
    rn = {x for _, x in want} | attrs
    # edits
    changed, report = False, []
    for m, p in mods.items():
        if m not in live_mods:
            report.append(f"module {m}: deleted ({sum(1 for _ in open(p))} lines)")
            if not dry:
                os.remove(p)
            changed = True
            continue
        kill, what = [], []
        for i, (dm, n, parent) in enumerate(defs):
            if dm != m or i in reached:
                continue
            if parent is not None and pidx[id(parent)] not in reached:
                continue                                              # inside a deleted class
            kill.append(span(n))
            what.append((parent.name + "." if parent else "") + n.name)
        t = trees[m]
        if m not in entries:
            kill += [span(n) for n in t.body if is_guard(n)]
            what += ["__main__"] * sum(is_guard(n) for n in t.body)
        src = open(p).read().split("\n")
        drop = set()
        for a, b in kill:
            drop |= set(range(a - 1, b))
        # imports: names the kept code of this module does not use and no kept module or test imports from it
        dead = lambda x: any(a <= x.lineno <= b for a, b in kill)
        used = set()
        for n in ast.walk(t):
            if isinstance(n, ast.Name) and not dead(n):
                used.add(n.id)
        used |= {nm for bd in list(binds.values()) + tbinds for src_ in bd.values() for b_, nm in src_ if b_ == m}
        repl = {}
        for n in ast.walk(t):
            if not isinstance(n, (ast.Import, ast.ImportFrom)) or any(a - 1 <= n.lineno - 1 < b for a, b in kill):
                continue
            keep = [a for a in n.names if (a.asname or a.name).split(".")[0] in used or a.name == "*" or a.name == "__future__"]
            if len(keep) == len(n.names):
                continue
            what.append("import " + ",".join(a.asname or a.name for a in n.names if a not in keep))
            ind = src[n.lineno - 1][:len(src[n.lineno - 1]) - len(src[n.lineno - 1].lstrip())]
            if keep:
                txt = ", ".join(a.name + (f" as {a.asname}" if a.asname else "") for a in keep)
                line = (f"from {'.' * n.level}{n.module or ''} import {txt}" if isinstance(n, ast.ImportFrom) else f"import {txt}")
            else:
                parent_body = next(x for x in ast.walk(t) for f in ("body", "orelse", "handlers", "finalbody")
                                   if isinstance(getattr(x, f, None), list) and n in getattr(x, f))
                sib = [s for f in ("body", "orelse", "finalbody") for s in (getattr(parent_body, f, None) or []) if n in (getattr(parent_body, f) or [])]
                line = "pass" if len([s for s in sib if not (isinstance(s, (ast.Import, ast.ImportFrom)))]) == 0 else None
            com = src[n.end_lineno - 1].split("#", 1)
            if line is not None and len(com) > 1 and n.lineno == n.end_lineno:
                line = f"{line:66s}#{com[1]}" if len(ind + line) < 66 else f"{line}  #{com[1]}"
            repl[n.lineno - 1] = (n.end_lineno, None if line is None else ind + line)
        if not kill and not repl:
            continue
        changed = True
        out, i = [], 0
        while i < len(src):
            if i in repl:
                end, line = repl[i]
                if line is not None:
                    out.append(line)
                i = end
                continue
            if i not in drop:
                out.append(src[i])
            i += 1
        s = "\n".join(out)
        while "\n\n\n\n" in s:
            s = s.replace("\n\n\n\n", "\n\n\n")
        ast.parse(s)                                                  # still valid
        report.append(f"{m}: -{len(src) - len(out)} lines: " + ", ".join(what))
        if not dry:
            open(p, "w").write(s.rstrip("\n") + "\n")
    return changed, report


for it in range(20):
    ch, rep = one_pass()
    for r in rep:
        print(r[:600])
    if not ch or dry:
        break
