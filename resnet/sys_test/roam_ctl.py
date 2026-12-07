#!/usr/bin/env python3
"""roam_ctl.py — controlador do corte ao vivo com commit ordenado (01/12).

Diferença para o cut_ctl.py: o commit NÃO é mais em paralelo em todos os nós.
  1. prepara  : todos os sys em paralelo (conferem/sobem kernels; nenhuma rota muda).
  2. instala  : todos os sys MENOS o nó de entrada (o do handler) gravam a versão nova
                no histórico, em paralelo; o controlador espera o ok de TODOS.
  3. oficializa: só então o nó de entrada grava. A partir daí o handler carimba a versão
                nova; como todos os nós adiante já a têm, nenhuma requisição mistura cortes.
Se algum nó falhar no passo 2, o nó de entrada não grava: a versão antiga continua valendo.

Chave do modelo (KEY) = prioridade<<8 | modelo. Ex.: R18F (6) prioridade 0 -> 6; prioridade 1 -> 262.
O DFG (pontos de corte válidos) vem do modelo (KEY & 0xFF).

Rode de dentro de resnet/sys_test/ (usa fase3_table.py e ../models.json).
  python3 roam_ctl.py show  --sys A:9999,B:9999 --entry A:9999
  python3 roam_ctl.py apply 262 19 A:18080 B:18080 --sys A:9999,B:9999 --entry A:9999
  python3 roam_ctl.py apply 262 all B:18080 --sys ... --entry ...   # modelo inteiro em B
  python3 roam_ctl.py apply 262 none --sys ... --entry ...
  opções: --order entry-last (padrão) | parallel | entry-first   --delay-ms N (só entry-first: atraso
          proposital entre o nó de entrada e os demais, para a ablação)
Log: roam_ctl_log.csv (uma linha por troca) e roam_ctl_versions.jsonl (versão -> faixas, por chave).
"""
import json
import os
import socket
import struct
import sys
import threading
import time

LOG = "roam_ctl_log.csv"
VLOG = "roam_ctl_versions.jsonl"
VER_FILE = "cut_ctl_version.txt"  # o mesmo contador do cut_ctl: versões nunca se repetem entre os dois
_ver_lock = threading.Lock()
_log_lock = threading.Lock()


def next_version():
    """Versão do corte, igual em todos os nós (16 bits altos do model_id). Segura entre threads."""
    with _ver_lock:
        try:
            v = int(open(VER_FILE).read().strip())
        except (OSError, ValueError):
            v = int(time.time()) % 60000
        v = v + 1 if v < 65535 else 1
        with open(VER_FILE, "w") as f:
            f.write(str(v))
        return v


def send(addr, msg, timeout=300.0):
    host, port = addr.rsplit(":", 1)
    data = json.dumps(msg).encode()
    with socket.create_connection((host, int(port)), timeout=timeout) as s:
        s.sendall(struct.pack(">I", len(data)) + data)
        hdr = b""
        while len(hdr) < 4:
            c = s.recv(4 - len(hdr))
            if not c:
                raise ConnectionError("sys fechou a conexão sem responder")
            hdr += c
        n = struct.unpack(">I", hdr)[0]
        body = b""
        while len(body) < n:
            c = s.recv(n - len(body))
            if not c:
                raise ConnectionError("resposta incompleta do sys")
            body += c
    return json.loads(body)


def to_all(addrs, msg):
    """Mesma mensagem para vários sys em paralelo; devolve {addr: resposta}."""
    out = {}

    def one(a):
        try:
            out[a] = send(a, msg)
        except Exception as e:  # noqa: BLE001
            out[a] = {"ok": False, "err": str(e)}

    ths = [threading.Thread(target=one, args=(a,)) for a in addrs]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    return out


def ranges_for(key, points_tok, groups):
    import fase3_table as ft  # mesmo diretório (sys_test)
    model = int(key) & 0xFF
    _, steps = ft.load_dfg(model)
    by_name = {st["name"]: st["step"] for st in steps}
    valid = {k for k, *_ in ft.valid_cuts(steps)}
    last = max(st["step"] for st in steps)
    if str(points_tok) == "all":  # modelo inteiro num grupo só
        if len(groups) != 1:
            raise ValueError("'all' pede exatamente 1 grupo")
        return [{"de": min(st["step"] for st in steps), "ate": last, "no": groups[0]}]
    points = []
    for tok in str(points_tok).split(","):
        k = int(tok) if tok.isdigit() else by_name.get(tok)
        if k is None:
            raise ValueError(f"camada {tok!r} não existe no modelo {model}")
        if k not in valid:
            raise ValueError(f"passo {k} não é ponto de corte válido no modelo {model} (python3 fase3_table.py cuts {model})")
        points.append(k)
    points = sorted(set(points))
    if len(groups) != len(points) + 1:
        raise ValueError(f"{len(points)} ponto(s) de corte pedem {len(points) + 1} grupos; vieram {len(groups)}")
    last = max(st["step"] for st in steps)
    b = [0] + points + [last]
    return [{"de": b[i] + 1, "ate": b[i + 1], "no": groups[i]} for i in range(len(groups))]


def _commit(sys_addrs, entry, msg, order, delay_ms):
    """Grava `msg` (commit) nos nós na ordem pedida. Devolve (ok, respostas, t_downstream, t_entry)."""
    others = [a for a in sys_addrs if a != entry]
    rep = {}
    if order == "parallel":
        rep = to_all(sys_addrs, msg)
        t = time.time()
        return all(r.get("ok") for r in rep.values()), rep, t, t
    if order == "entry-first":
        rep.update(to_all([entry], msg))
        t_entry = time.time()
        if delay_ms:
            time.sleep(delay_ms / 1000.0)
        rep.update(to_all(others, msg))
        return all(r.get("ok") for r in rep.values()), rep, time.time(), t_entry
    # entry-last (padrão)
    rep.update(to_all(others, msg))
    t_down = time.time()
    if not all(r.get("ok") for r in rep.values()):
        return False, rep, t_down, None  # entrada não grava: vale a versão antiga
    rep.update(to_all([entry], msg))
    return all(r.get("ok") for r in rep.values()), rep, t_down, time.time()


def apply(key, points_tok, groups, sys_addrs, entry, order="entry-last", delay_ms=0, label="", quiet=False):
    """Uma troca de corte para a chave `key`. Devolve dict com tempos, versão e ok."""
    if entry not in sys_addrs:
        raise ValueError(f"--entry {entry} precisa estar em --sys")
    t0 = time.time()
    ver = next_version()
    built = []
    if str(points_tok) == "none":
        ranges = []
        msg = {"op": "uncut", "model": str(key), "version": ver}
        t1 = time.time()
    else:
        ranges = ranges_for(key, points_tok, groups)
        prep = to_all(sys_addrs, {"op": "cut", "model": str(key), "ranges": ranges, "commit": False})
        t1 = time.time()
        bad = {a: r for a, r in prep.items() if not r.get("ok")}
        if bad:
            res = dict(key=key, version=ver, ok=False, err=f"preparação falhou: {bad}", t_start=t0, t_prepared=t1,
                       t_downstream=None, t_committed=None, ranges=ranges, order=order, label=label, built=[])
            _log(res, points_tok, groups)
            if not quiet:
                print(f"[ERRO] chave {key}: preparação falhou, nenhuma rota trocada: {bad}")
            return res
        built = sorted({k for r in prep.values() for k in r.get("built", [])})
        msg = {"op": "cut", "model": str(key), "ranges": ranges, "commit": True, "version": ver}
    ok, rep, t_down, t_entry = _commit(sys_addrs, entry, msg, order, delay_ms)
    res = dict(key=key, version=ver, ok=ok, err="" if ok else json.dumps(rep, ensure_ascii=False), t_start=t0,
               t_prepared=t1, t_downstream=t_down, t_committed=t_entry, ranges=ranges, order=order, label=label,
               built=built)
    _log(res, points_tok, groups)
    if not quiet:
        desc = " | ".join(f"{r['de']}..{r['ate']} -> {r['no']}" for r in ranges) or "sem corte"
        tp = 1000 * (t1 - t0)
        td = 1000 * (t_down - t1)
        te = 1000 * ((t_entry or t_down) - t_down)
        print(f"{time.strftime('%H:%M:%S')} chave {key}: {desc} [v{ver}; {order}; prepara {tp:.0f} ms, "
              f"demais nós {td:.0f} ms, entrada +{te:.0f} ms; montados: {built or 'nenhum'}] {'ok' if ok else 'FALHOU ' + res['err']}")
    return res


def _log(res, points_tok, groups):
    import csv
    ms = lambda t: "" if t is None else int(t * 1000)  # noqa: E731
    with _log_lock:
        new = not os.path.exists(LOG)
        with open(LOG, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["t_start_ms", "t_prepared_ms", "t_downstream_ms", "t_committed_ms", "key", "version",
                            "points", "groups", "order", "ok", "built", "label"])
            w.writerow([ms(res["t_start"]), ms(res["t_prepared"]), ms(res["t_downstream"]), ms(res["t_committed"]),
                        res["key"], res["version"], points_tok, "|".join(groups), res["order"], int(res["ok"]),
                        "|".join(map(str, res["built"])), res["label"]])
        with open(VLOG, "a") as f:
            f.write(json.dumps({"key": int(res["key"]), "version": res["version"], "ranges": res["ranges"],
                                "ok": res["ok"], "t_committed_ms": ms(res["t_committed"]), "label": res["label"]}) + "\n")


def _opt(args, name, default=None):
    if name in args:
        i = args.index(name)
        v = args[i + 1]
        del args[i:i + 2]
        return v
    return default


def main():
    if os.path.basename(os.getcwd()) != "sys_test":
        sys.exit("rode de dentro de resnet/sys_test/")
    args = sys.argv[1:]
    sysa = _opt(args, "--sys")
    entry = _opt(args, "--entry")
    order = _opt(args, "--order", "entry-last")
    delay = int(_opt(args, "--delay-ms", "0"))
    if not args or not sysa:
        sys.exit(__doc__)
    addrs = [a for a in sysa.split(",") if a]
    if args[0] == "show":
        for a, r in to_all(addrs, {"op": "show"}).items():
            print(a, json.dumps(r, ensure_ascii=False))
    elif args[0] == "apply":
        if len(args) < 3 or not entry:
            sys.exit("uso: apply <chave> <pontos|none> [grupos...] --sys ... --entry ip:9999")
        r = apply(args[1], args[2], args[3:], addrs, entry, order=order, delay_ms=delay, label="apply")
        sys.exit(0 if r["ok"] else 1)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
