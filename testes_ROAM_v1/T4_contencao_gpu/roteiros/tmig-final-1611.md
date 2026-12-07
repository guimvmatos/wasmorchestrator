# T-MIG final — GPU tomada: detectar e reagir (16/11)

**Só este arquivo.** Substitui a continuação anterior. Passos F1 a F25, na ordem. Cada bloco diz a máquina, o terminal e se é root.

**Desenho:** ResNet-18F serve na T1000 do peach (cliente no luigi). Aos 30 s um app prioritário (matmul por WebGPU) entra na T1000 por 60 s. O controlador **detecta pelo driver** (`nvidia-smi`, a cada 50 ms) que outro processo entrou na GPU e reage; quando o app sai, traz tudo de volta. Cinco reações, 2 rodadas cada:

1. sem migrar (dividem a T1000) · 2. corte para a CPU local · 3. tudo para a CPU local · 4. corte para a RTX 4050 do notebook · 5. tudo para a RTX 4050 do notebook.

**Medidas:** atraso da detecção (início do app → detecção), detecção → corte gravado, latência da inferência no tempo, vazão do app prioritário em janelas de 0,25 s (quanto perde e em quanto tempo estabiliza), corretude.

**Terminais:** peach T1 = sys · T2 = grupo de CPU local · T3 = handler · T4 = comandos · luigi = cliente · notebook N-1 = sys · N-2 = comandos. Nos cenários: **primeiro o luigi, depois o peach T4**; esperar o cliente terminar antes do próximo.

## F1 — notebook, como guimvmatos — publicar controlador e app prioritária novos
- [ ] feito

```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator
md5sum resnet/sys_test/tmig_ctl.py resnet/sys_test/prio_app.py
git add resnet/sys_test/tmig_ctl.py resnet/sys_test/prio_app.py
git commit -m "T-MIG: detecção pela tabela de processos do nvidia-smi; vazão do app prioritário em janelas de 0,25 s"
git push
```
md5 esperado: `aa9c5b7e…` (tmig_ctl.py) e `dd441b66…` (prio_app.py).

## F2 — peach T4, root — atualizar e parar tudo que está rodando
- [ ] feito

Antes: Ctrl+C no **peach T1, T2, T3**.
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator
sudo -u guimvmatos git pull
md5sum /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test/tmig_ctl.py /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test/prio_app.py
pkill -f "release/runtime"; pkill -f "target/release/sys"; pkill -f "release/client 8050"
docker ps -q
echo performance | tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor > /dev/null
nvidia-smi -pm 1; nvidia-smi -lgc 2100,2100
```
`docker ps -q` tem de voltar vazio.

## F3 — peach T1, root — montar o grupo de CPU (uma vez)
- [ ] feito

```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
python3 fase3_table.py init 1 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24
source /root/.cargo/env
taskset -c 0,2,4,6,12,14 cargo run --release -- 1 200.18.102.33 --no-gpu
```
Quando aparecer `Grupo 0 no ar em 200.18.102.33:18080`: **Ctrl+C** e, no mesmo terminal:
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
pkill -f "release/runtime"
cp kernel_0_gpu.wasm kernel_cpu24.wasm
md5sum kernel_cpu24.wasm; ls -la kernel_cpu24.wasm
```

## F4 — peach T1, root — sys com o grupo de GPU na T1000 (deixar rodando)
- [ ] feito

```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
source /root/.cargo/env
taskset -c 0,2,4,6,12,14 cargo run --release -- 1 200.18.102.33
```
Esperar `Grupo 0 no ar em 200.18.102.33:18080`.

## F5 — peach T2, root — grupo de CPU local do peach (deixar rodando)
- [ ] feito

```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
WASMORCH_NO_GPU=1 taskset -c 0,2,4,6,12,14 ../../wasi-gfx-runtime/target/release/runtime --wasm kernel_cpu24.wasm --port 18095 --ip 200.18.102.33
```

## F6 — peach T3, root — handler (deixar rodando)
- [ ] feito

```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/components/handler
./target/release/client 8050 0.0.0.0
```

## F7 — notebook N-1, root — sys do notebook na RTX 4050 (deixar rodando até o fim)
- [ ] feito

```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
pkill -f "release/runtime"; pkill -f "target/release/sys"
nvidia-smi -pm 1; nvidia-smi -lgc 3105,3105; nvidia-smi -lmc 8001,8001
echo performance | tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor > /dev/null
python3 fase3_table.py init 2 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24
source /root/.cargo/env
cargo run --release -- 2 200.18.102.19
```
Esperar `Grupo 0 no ar em 200.18.102.19:18080`.

## F8 — luigi, root — preparar o cliente
- [ ] feito

```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client
ls -la target/release/client input_image2.bin
nc -zv 200.18.102.33 8050
```

## F9 — peach T4, root — conferir tudo e testar a detecção
- [ ] feito

```
hostname
nc -zv 200.18.102.33 18080; nc -zv 200.18.102.33 18095; nc -zv 200.18.102.33 8050; nc -zv 200.18.102.19 18080; nc -zv 200.18.102.19 9999
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
python3 cut_ctl.py show --sys 200.18.102.33:9999,200.18.102.19:9999
nvidia-smi | tail -8
/root/venv_ort/bin/python3 prio_app.py --seconds 5 --n 1024 --window 0.25 --csv /tmp/prio_check.csv --label check --pidfile /tmp/prio_check.pid & sleep 3; nvidia-smi | tail -8; wait
```
**Me mande esta saída.** O primeiro `nvidia-smi` deve listar só o `runtime`; o segundo tem de listar também o `python3` (é isso que o controlador detecta). Se o `python3` não aparecer, parar.

## F10 — Referência A — inferência sozinha na T1000
- [ ] feito

**luigi, root** (primeiro):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client
./target/release/client 800000 6 input_image2.bin 200.18.102.33:8050 --warmup 20 --reps 600 --csv final_1611.csv --label REF-T1000 --listen 0.0.0.0:9000
```
No luigi e no peach T4, logo antes: `date +%s.%3N` (desvio de relógio).

## F11 — Referência B — inferência sozinha na CPU local do peach
- [ ] feito

**peach T4, root** (primeiro):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
python3 cut_ctl.py apply 6 19 200.18.102.33:18095 200.18.102.33:18095 --sys 200.18.102.33:9999
```
**luigi, root** (primeiro):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client
./target/release/client 801000 6 input_image2.bin 200.18.102.33:8050 --warmup 2 --reps 40 --csv final_1611.csv --label REF-CPU-local --listen 0.0.0.0:9000
```
**peach T4, root** (depois):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
python3 cut_ctl.py apply 6 none --sys 200.18.102.33:9999
```

## F12 — Referência C — inferência sozinha na RTX 4050 do notebook
- [ ] feito

**peach T4, root** (primeiro):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
python3 cut_ctl.py apply 6 19 200.18.102.19:18080 200.18.102.19:18080 --sys 200.18.102.33:9999,200.18.102.19:9999
```
**luigi, root** (primeiro):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client
./target/release/client 802000 6 input_image2.bin 200.18.102.33:8050 --warmup 10 --reps 400 --csv final_1611.csv --label REF-RTX4050 --listen 0.0.0.0:9000
```
**peach T4, root** (depois):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
python3 cut_ctl.py apply 6 none --sys 200.18.102.33:9999,200.18.102.19:9999
```

## F13 — Referência D — app prioritária sozinha na T1000
- [ ] feito

**peach T4, root:**
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
/root/venv_ort/bin/python3 prio_app.py --seconds 30 --n 1024 --window 0.25 --csv final_prio_1611.csv --label REF-prio-sozinha
```

## F14 — Cenário 1, rodada 1 — sem migrar: inferência e app dividem a T1000
- [ ] feito

**luigi, root** (primeiro):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client
./target/release/client 804000 6 input_image2.bin 200.18.102.33:8050 --warmup 20 --reps 2000 --csv final_1611.csv --label C1-off-shared-r1 --listen 0.0.0.0:9000
```
**peach T4, root** (logo em seguida, em até ~2 s):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
python3 tmig_ctl.py --trigger gpu --poll-ms 50 --mode off --model 6 --a 200.18.102.33:18080 --b 200.18.102.33:18095 --sys 200.18.102.33:9999 --log final_ctl_1611.csv --label C1-off-shared-r1 & sleep 30; /root/venv_ort/bin/python3 prio_app.py --seconds 60 --n 1024 --window 0.25 --csv final_prio_1611.csv --label C1-off-shared-r1; wait
```

## F15 — Cenário 2, rodada 1 — corte para a CPU local (passos 1..19 na CPU do peach)
- [ ] feito

**luigi, root** (primeiro):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client
./target/release/client 807000 6 input_image2.bin 200.18.102.33:8050 --warmup 20 --reps 1450 --csv final_1611.csv --label C2-partial-local-r1 --listen 0.0.0.0:9000
```
**peach T4, root** (logo em seguida, em até ~2 s):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
python3 tmig_ctl.py --trigger gpu --poll-ms 50 --mode partial --k 19 --model 6 --a 200.18.102.33:18080 --b 200.18.102.33:18095 --sys 200.18.102.33:9999 --log final_ctl_1611.csv --label C2-partial-local-r1 & sleep 30; /root/venv_ort/bin/python3 prio_app.py --seconds 60 --n 1024 --window 0.25 --csv final_prio_1611.csv --label C2-partial-local-r1; wait
```

## F16 — Cenário 3, rodada 1 — tudo para a CPU local do peach
- [ ] feito

**luigi, root** (primeiro):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client
./target/release/client 810000 6 input_image2.bin 200.18.102.33:8050 --warmup 20 --reps 1400 --csv final_1611.csv --label C3-full-local-r1 --listen 0.0.0.0:9000
```
**peach T4, root** (logo em seguida, em até ~2 s):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
python3 tmig_ctl.py --trigger gpu --poll-ms 50 --mode full --model 6 --a 200.18.102.33:18080 --b 200.18.102.33:18095 --sys 200.18.102.33:9999 --log final_ctl_1611.csv --label C3-full-local-r1 & sleep 30; /root/venv_ort/bin/python3 prio_app.py --seconds 60 --n 1024 --window 0.25 --csv final_prio_1611.csv --label C3-full-local-r1; wait
```

## F17 — Cenário 4, rodada 1 — corte para a RTX 4050 do notebook (passos 1..19)
- [ ] feito

**luigi, root** (primeiro):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client
./target/release/client 813000 6 input_image2.bin 200.18.102.33:8050 --warmup 20 --reps 2400 --csv final_1611.csv --label C4-partial-nb-r1 --listen 0.0.0.0:9000
```
**peach T4, root** (logo em seguida, em até ~2 s):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
python3 tmig_ctl.py --trigger gpu --poll-ms 50 --mode partial --k 19 --model 6 --a 200.18.102.33:18080 --b 200.18.102.19:18080 --sys 200.18.102.33:9999,200.18.102.19:9999 --log final_ctl_1611.csv --label C4-partial-nb-r1 & sleep 30; /root/venv_ort/bin/python3 prio_app.py --seconds 60 --n 1024 --window 0.25 --csv final_prio_1611.csv --label C4-partial-nb-r1; wait
```

## F18 — Cenário 5, rodada 1 — tudo para a RTX 4050 do notebook
- [ ] feito

**luigi, root** (primeiro):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client
./target/release/client 816000 6 input_image2.bin 200.18.102.33:8050 --warmup 20 --reps 3000 --csv final_1611.csv --label C5-full-nb-r1 --listen 0.0.0.0:9000
```
**peach T4, root** (logo em seguida, em até ~2 s):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
python3 tmig_ctl.py --trigger gpu --poll-ms 50 --mode full --model 6 --a 200.18.102.33:18080 --b 200.18.102.19:18080 --sys 200.18.102.33:9999,200.18.102.19:9999 --log final_ctl_1611.csv --label C5-full-nb-r1 & sleep 30; /root/venv_ort/bin/python3 prio_app.py --seconds 60 --n 1024 --window 0.25 --csv final_prio_1611.csv --label C5-full-nb-r1; wait
```

## F19 — Cenário 1, rodada 2 — sem migrar: inferência e app dividem a T1000
- [ ] feito

**luigi, root** (primeiro):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client
./target/release/client 819000 6 input_image2.bin 200.18.102.33:8050 --warmup 20 --reps 2000 --csv final_1611.csv --label C1-off-shared-r2 --listen 0.0.0.0:9000
```
**peach T4, root** (logo em seguida, em até ~2 s):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
python3 tmig_ctl.py --trigger gpu --poll-ms 50 --mode off --model 6 --a 200.18.102.33:18080 --b 200.18.102.33:18095 --sys 200.18.102.33:9999 --log final_ctl_1611.csv --label C1-off-shared-r2 & sleep 30; /root/venv_ort/bin/python3 prio_app.py --seconds 60 --n 1024 --window 0.25 --csv final_prio_1611.csv --label C1-off-shared-r2; wait
```

## F20 — Cenário 2, rodada 2 — corte para a CPU local (passos 1..19 na CPU do peach)
- [ ] feito

**luigi, root** (primeiro):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client
./target/release/client 822000 6 input_image2.bin 200.18.102.33:8050 --warmup 20 --reps 1450 --csv final_1611.csv --label C2-partial-local-r2 --listen 0.0.0.0:9000
```
**peach T4, root** (logo em seguida, em até ~2 s):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
python3 tmig_ctl.py --trigger gpu --poll-ms 50 --mode partial --k 19 --model 6 --a 200.18.102.33:18080 --b 200.18.102.33:18095 --sys 200.18.102.33:9999 --log final_ctl_1611.csv --label C2-partial-local-r2 & sleep 30; /root/venv_ort/bin/python3 prio_app.py --seconds 60 --n 1024 --window 0.25 --csv final_prio_1611.csv --label C2-partial-local-r2; wait
```

## F21 — Cenário 3, rodada 2 — tudo para a CPU local do peach
- [ ] feito

**luigi, root** (primeiro):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client
./target/release/client 825000 6 input_image2.bin 200.18.102.33:8050 --warmup 20 --reps 1400 --csv final_1611.csv --label C3-full-local-r2 --listen 0.0.0.0:9000
```
**peach T4, root** (logo em seguida, em até ~2 s):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
python3 tmig_ctl.py --trigger gpu --poll-ms 50 --mode full --model 6 --a 200.18.102.33:18080 --b 200.18.102.33:18095 --sys 200.18.102.33:9999 --log final_ctl_1611.csv --label C3-full-local-r2 & sleep 30; /root/venv_ort/bin/python3 prio_app.py --seconds 60 --n 1024 --window 0.25 --csv final_prio_1611.csv --label C3-full-local-r2; wait
```

## F22 — Cenário 4, rodada 2 — corte para a RTX 4050 do notebook (passos 1..19)
- [ ] feito

**luigi, root** (primeiro):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client
./target/release/client 828000 6 input_image2.bin 200.18.102.33:8050 --warmup 20 --reps 2400 --csv final_1611.csv --label C4-partial-nb-r2 --listen 0.0.0.0:9000
```
**peach T4, root** (logo em seguida, em até ~2 s):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
python3 tmig_ctl.py --trigger gpu --poll-ms 50 --mode partial --k 19 --model 6 --a 200.18.102.33:18080 --b 200.18.102.19:18080 --sys 200.18.102.33:9999,200.18.102.19:9999 --log final_ctl_1611.csv --label C4-partial-nb-r2 & sleep 30; /root/venv_ort/bin/python3 prio_app.py --seconds 60 --n 1024 --window 0.25 --csv final_prio_1611.csv --label C4-partial-nb-r2; wait
```

## F23 — Cenário 5, rodada 2 — tudo para a RTX 4050 do notebook
- [ ] feito

**luigi, root** (primeiro):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client
./target/release/client 831000 6 input_image2.bin 200.18.102.33:8050 --warmup 20 --reps 3000 --csv final_1611.csv --label C5-full-nb-r2 --listen 0.0.0.0:9000
```
**peach T4, root** (logo em seguida, em até ~2 s):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
python3 tmig_ctl.py --trigger gpu --poll-ms 50 --mode full --model 6 --a 200.18.102.33:18080 --b 200.18.102.19:18080 --sys 200.18.102.33:9999,200.18.102.19:9999 --log final_ctl_1611.csv --label C5-full-nb-r2 & sleep 30; /root/venv_ort/bin/python3 prio_app.py --seconds 60 --n 1024 --window 0.25 --csv final_prio_1611.csv --label C5-full-nb-r2; wait
```

## F24 — Fim — notebook
- [ ] feito

Ctrl+C no **notebook N-1**. Depois, **notebook N-2, root:**
```
hostname
pkill -f "release/runtime"; pkill -f "target/release/sys"
nvidia-smi -rgc; nvidia-smi -rmc
echo powersave | tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
```

## F25 — Fim — peach, luigi e coleta
- [ ] feito

Ctrl+C no **peach T1, T2, T3**. Depois, **peach T4, root:**
```
hostname
pkill -f "release/runtime"; pkill -f "target/release/sys"
nvidia-smi -rgc
echo powersave | tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
docker start $(cat /tmp/docker_tmig.txt)
docker ps --format '{{.Names}}'
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
tar czf /tmp/final_peach.tgz final_ctl_1611.csv final_prio_1611.csv tmig_1611.csv prio_1611.csv tmig_rede_1611.csv 2>/dev/null; chmod 644 /tmp/final_peach.tgz; tar tzf /tmp/final_peach.tgz
```
**luigi, root:**
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client
tar czf /tmp/final_luigi.tgz final_1611.csv tmig_1611.csv; chmod 644 /tmp/final_luigi.tgz; ls -la /tmp/final_luigi.tgz
```
**notebook, como guimvmatos:**
```
hostname
mkdir -p /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client/tmig_1611
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client/tmig_1611
scp superpeach:/tmp/final_peach.tgz .
scp superluigi:/tmp/final_luigi.tgz .
for f in *.tgz; do tar xzf $f; done; ls -la
```
