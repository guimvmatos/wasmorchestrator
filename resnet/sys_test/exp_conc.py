#!/usr/bin/env python3
"""exp_conc.py — experimento de concorrência + cortes ao vivo, sem intervenção manual (01/12).

Rode no luigi, de dentro de resnet/sys_test/ (usa roam_ctl.py e fase3_table.py):
  python3 exp_conc.py conc_cfg.json            # experimento completo
  python3 exp_conc.py conc_cfg.json --check    # só confere conexões, binário, entradas e pontos de corte

O que faz, nesta ordem:
  0. confere tudo (sys de cada nó, handler, binário do cliente, entradas, cortes do cenário);
  1. zera o estado: "sem corte" para a chave de cada cliente (tudo no grupo do nó de entrada);
  2. rampa: sobe um cliente a cada `ramp_s` segundos, cada um no SEU PRÓPRIO PROCESSO
     (porta de resposta, faixa de request_id e CSV próprios);
  3. espera `after_ramp_s`;
  4. fases: em cada fase, todos os cortes da fase são disparados AO MESMO TEMPO (uma thread por
     corte; cada corte usa o commit ordenado do roam_ctl) e depois espera `hold_s`;
  5. encerra os clientes e grava tudo em conc_<data_hora>/ (CSVs dos clientes, logs, events.json).
"""
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time

import roam_ctl as rc


def now_ms():
    return int(time.time() * 1000)


def tcp_ok(addr, timeout=3.0):
    host, port = addr.rsplit(":", 1)
    try:
        with socket.create_connection((host, int(port)), timeout=timeout):
            return True
    except OSError:
        return False


def main():
    if os.path.basename(os.getcwd()) != "sys_test":
        sys.exit("rode de dentro de resnet/sys_test/")
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    cfg = json.load(open(sys.argv[1]))
    only_check = "--check" in sys.argv

    sysa = cfg["sys"]                       # nome -> ip:9999
    groups = cfg["groups"]                  # nome -> ip:18080
    entry = sysa[cfg["entry"]]
    sys_list = list(sysa.values())
    clients = cfg["clients"]
    by_name = {c["name"]: c for c in clients}
    key_of = lambda c: (int(c["prio"]) << 8) | int(c["model"])  # noqa: E731
    order = cfg.get("order", "entry-last")

    # ---------- 0. conferências ----------
    problems = []
    for n, a in sysa.items():
        try:
            if not rc.send(a, {"op": "show"}, timeout=5).get("ok"):
                problems.append(f"sys {n} ({a}) respondeu sem ok")
        except OSError as e:
            problems.append(f"sys {n} ({a}) não responde: {e}")
    if not tcp_ok(cfg["handler"]):
        problems.append(f"handler {cfg['handler']} não responde")
    if not os.path.isfile(cfg["client_bin"]):
        problems.append(f"binário do cliente não existe: {cfg['client_bin']}")
    for k, p in cfg["inputs"].items():
        if not os.path.isfile(p):
            problems.append(f"entrada '{k}' não existe: {p}")
    for ph in cfg["phases"]:
        for ct in ph["cuts"]:
            c = by_name.get(ct["client"])
            if c is None:
                problems.append(f"fase {ph['label']}: cliente {ct['client']} não existe")
                continue
            try:
                rc.ranges_for(key_of(c), ct["points"], [groups[g] for g in ct["groups"]]) if ct["points"] != "none" else None
            except (ValueError, KeyError) as e:
                problems.append(f"fase {ph['label']}, {ct['client']}: {e}")
    ports = [c["port"] for c in clients]
    if len(set(ports)) != len(ports):
        problems.append("portas de resposta repetidas entre clientes")
    if problems:
        print("PROBLEMAS:\n  " + "\n  ".join(problems))
        sys.exit(1)
    print(f"conferência ok: {len(sysa)} sys, handler, {len(clients)} clientes, "
          f"{sum(len(p['cuts']) for p in cfg['phases'])} cortes em {len(cfg['phases'])} fase(s)")
    for n, r in rc.to_all(sys_list, {"op": "show"}).items():
        print(f"  {n}: grupos {[(g['port'], len(g['kernels'])) for g in r.get('groups', [])]}")
    if only_check:
        return

    tag = time.strftime("%d%m_%H%M%S")
    out = os.path.abspath(f"conc_{tag}")
    os.makedirs(out)
    ev = {"tag": tag, "cfg": cfg, "t0_ms": now_ms(), "clients": {}, "cuts": [], "resets": [], "phases": []}
    rid_root = 1_000_000_000 + (int(time.time() // 60) % 200) * 10_000_000

    def save():
        with open(os.path.join(out, "events.json"), "w") as f:
            json.dump(ev, f, indent=1)

    # ---------- 1. estado inicial conhecido ----------
    print("zerando: sem corte para todas as chaves")
    for c in clients:
        r = rc.apply(key_of(c), "none", [], sys_list, entry, order=order, label=f"reset-{c['name']}", quiet=True)
        ev["resets"].append({k: r[k] for k in ("key", "version", "ok", "t_committed")})
        if not r["ok"]:
            sys.exit(f"reset falhou para {c['name']}: {r['err']}")
    save()

    procs = {}

    def stop_all():
        for p in procs.values():
            if p.poll() is None:
                p.send_signal(signal.SIGTERM)
        t_end = time.time() + 5
        for p in procs.values():
            try:
                p.wait(timeout=max(0.1, t_end - time.time()))
            except subprocess.TimeoutExpired:
                p.kill()

    try:
        # ---------- 2. rampa ----------
        for i, c in enumerate(clients):
            rid = rid_root + i * 1_000_000
            csv = os.path.join(out, f"{c['name']}.csv")
            cmd = [cfg["client_bin"], str(rid), str(key_of(c)), cfg["inputs"][c["input"]], cfg["handler"],
                   "--warmup", "0", "--reps", "10000000", "--csv", csv, "--label", c["name"],
                   "--listen", f"0.0.0.0:{c['port']}"]
            logf = open(os.path.join(out, f"{c['name']}.log"), "w")
            procs[c["name"]] = subprocess.Popen(cmd, cwd=out, stdout=logf, stderr=subprocess.STDOUT)
            ev["clients"][c["name"]] = {"t_start_ms": now_ms(), "key": key_of(c), "model": c["model"],
                                        "prio": c["prio"], "rid_base": rid, "port": c["port"], "csv": os.path.basename(csv)}
            save()
            print(f"{time.strftime('%H:%M:%S')} cliente {i + 1}/{len(clients)} no ar: {c['name']} (chave {key_of(c)}, porta {c['port']})")
            if i < len(clients) - 1:
                time.sleep(cfg["ramp_s"])
        time.sleep(cfg["after_ramp_s"])
        dead = [n for n, p in procs.items() if p.poll() is not None]
        if dead:
            print(f"[AVISO] clientes que pararam sozinhos: {dead} (veja {out}/<nome>.log)")

        # ---------- 4. fases de corte ----------
        for ph in cfg["phases"]:
            print(f"{time.strftime('%H:%M:%S')} fase '{ph['label']}': {len(ph['cuts'])} cortes ao mesmo tempo")
            results = [None] * len(ph["cuts"])

            def run(j, ct):
                c = by_name[ct["client"]]
                gl = [groups[g] for g in ct.get("groups", [])]
                results[j] = rc.apply(key_of(c), ct["points"], gl, sys_list, entry,
                                      order=ph.get("order", order), delay_ms=ph.get("delay_ms", 0),
                                      label=f"{ph['label']}-{c['name']}")

            t_ph = now_ms()
            ths = [threading.Thread(target=run, args=(j, ct)) for j, ct in enumerate(ph["cuts"])]
            for t in ths:
                t.start()
            for t in ths:
                t.join()
            for ct, r in zip(ph["cuts"], results):
                ev["cuts"].append({"phase": ph["label"], "client": ct["client"], "key": r["key"], "version": r["version"],
                                   "ok": r["ok"], "err": r["err"], "ranges": r["ranges"], "order": r["order"],
                                   "t_start_ms": int(r["t_start"] * 1000),
                                   "t_prepared_ms": int(r["t_prepared"] * 1000),
                                   "t_downstream_ms": int(r["t_downstream"] * 1000) if r["t_downstream"] else None,
                                   "t_committed_ms": int(r["t_committed"] * 1000) if r["t_committed"] else None})
            ev["phases"].append({"label": ph["label"], "t_start_ms": t_ph, "t_done_ms": now_ms(), "hold_s": ph["hold_s"]})
            save()
            bad = [ct["client"] for ct, r in zip(ph["cuts"], results) if not r["ok"]]
            if bad:
                print(f"[AVISO] cortes que falharam: {bad}")
            time.sleep(ph["hold_s"])
    except KeyboardInterrupt:
        print("interrompido (Ctrl+C): encerrando clientes e salvando o que houver")
    finally:
        stop_all()
        ev["t_end_ms"] = now_ms()
        save()
    for f in (rc.LOG, rc.VLOG):
        if os.path.exists(f):
            subprocess.run(["cp", f, out])
    n = {}
    for c in clients:
        p = os.path.join(out, f"{c['name']}.csv")
        n[c["name"]] = max(0, sum(1 for _ in open(p)) - 1) if os.path.exists(p) else 0
    print(f"fim. resultados em {out}")
    print("requisições por cliente: " + ", ".join(f"{k} {v}" for k, v in n.items()))


if __name__ == "__main__":
    main()
