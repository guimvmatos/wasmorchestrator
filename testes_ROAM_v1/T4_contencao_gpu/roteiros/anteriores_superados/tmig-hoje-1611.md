# T-MIG — sequência única de hoje (16/11, notebook no cabo 200.18.102.19)

**Use só este arquivo.** Rode os passos na ordem; cada um diz ONDE e COMO QUEM. Em cada teste com cliente: primeiro o cliente no luigi, depois (em até ~2 s) o bloco do peach terminal 4; espere o cliente terminar antes do próximo passo.

**Terminais:** peach T1 = sys | peach T2 = grupo B na iGPU | peach T3 = handler | peach T4 = comandos | luigi = cliente | notebook N-1 = sys do notebook | notebook N-2 = comandos.

## Já feito
- [x] Passo 0 (commit/push), N0 (notebook: IP 200.18.102.19, clocks), Passo 1 (pull, wgpu, prio_app na T1000 ~99 matmul/s), Passo 2 (clocks/containers), Passos 3–5 (sys, grupo B iGPU, handler no ar), Passo 6 (S0a)

Se o sys do notebook (N1) ainda não está no ar, comece pelo passo 1 abaixo; se já está, pule para o passo 2.

## Passo 1 — Notebook, root (terminal N-1): sys do notebook na RTX 4050 [N1]
- [ ] feito

```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
pkill -f "release/runtime"; pkill -f "target/release/sys"
python3 fase3_table.py init 2 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24
source /root/.cargo/env
cargo run --release -- 2 200.18.102.19
```
Esperar: `Grupo 0 no ar em 200.18.102.19:18080`. Deixar rodando.

## Passo 2 — Conferir alcance peach ↔ notebook [N2]
- [ ] feito

peach terminal 4 (root):
```
hostname
nc -zv 200.18.102.19 18080; nc -zv 200.18.102.19 9999
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
python3 cut_ctl.py show --sys 200.18.102.33:9999,200.18.102.19:9999
```
notebook (root, outro terminal):
```
hostname
nc -zv 200.18.102.33 18080; nc -zv 200.18.102.25 9000 || echo "luigi:9000 só abre com o cliente rodando (normal)"
ping -c 5 200.18.102.33 | tail -1
```
Se algum `nc` para o notebook falhar, parar e me mandar a saída (sem alcance de entrada no notebook não há parte N).

## Passo 3 — S0b: inferência sozinha na iGPU Intel
- [ ] feito

Peach, terminal 4 (root), mover tudo para B:
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
python3 cut_ctl.py apply 6 19 200.18.102.33:18090 200.18.102.33:18090 --sys 200.18.102.33:9999
```
luigi (root), logo depois:
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client
./target/release/client 711000 6 input_image2.bin 200.18.102.33:8050 --warmup 5 --reps 200 --csv tmig_ufscar.csv --label S0b-iGPU --listen 0.0.0.0:9000
```
Peach, terminal 4 (root), depois que o cliente terminar, voltar para A:
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
python3 cut_ctl.py apply 6 none --sys 200.18.102.33:9999
```
Esperado: mediana ~270 ms.

## Passo 4 — S0c: aplicação prioritária sozinha na T1000
- [ ] feito

```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
/root/venv_ort/bin/python3 prio_app.py --seconds 30 --n 1024 --csv prio_ufscar.csv --label S0c-sozinha
```

## Passo 5 — S1 rodada 1 (sem migrar) (iGPU no mesmo host)
- [ ] feito

luigi (root):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client
./target/release/client 712000 6 input_image2.bin 200.18.102.33:8050 --warmup 20 --reps 2500 --csv tmig_ufscar.csv --label S1-off-r1 --listen 0.0.0.0:9000
```
peach terminal 4 (root):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
python3 tmig_ctl.py --mode off --model 6 --a 200.18.102.33:18080 --b 200.18.102.33:18090 --sys 200.18.102.33:9999 --log tmig_ufscar.csv --label S1-off-r1 & sleep 30; /root/venv_ort/bin/python3 prio_app.py --seconds 60 --n 1024 --csv prio_ufscar.csv --label S1-off-r1; wait
```

## Passo 6 — S2 rodada 1 (migração total) (iGPU no mesmo host)
- [ ] feito

luigi (root):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client
./target/release/client 715000 6 input_image2.bin 200.18.102.33:8050 --warmup 20 --reps 2500 --csv tmig_ufscar.csv --label S2-full-r1 --listen 0.0.0.0:9000
```
peach terminal 4 (root):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
python3 tmig_ctl.py --mode full --model 6 --a 200.18.102.33:18080 --b 200.18.102.33:18090 --sys 200.18.102.33:9999 --log tmig_ufscar.csv --label S2-full-r1 & sleep 30; /root/venv_ort/bin/python3 prio_app.py --seconds 60 --n 1024 --csv prio_ufscar.csv --label S2-full-r1; wait
```

## Passo 7 — S3 rodada 1 (alívio parcial) (iGPU no mesmo host)
- [ ] feito

luigi (root):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client
./target/release/client 718000 6 input_image2.bin 200.18.102.33:8050 --warmup 20 --reps 2500 --csv tmig_ufscar.csv --label S3-partial-r1 --listen 0.0.0.0:9000
```
peach terminal 4 (root):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
python3 tmig_ctl.py --mode partial --k 19 --model 6 --a 200.18.102.33:18080 --b 200.18.102.33:18090 --sys 200.18.102.33:9999 --log tmig_ufscar.csv --label S3-partial-r1 & sleep 30; /root/venv_ort/bin/python3 prio_app.py --seconds 60 --n 1024 --csv prio_ufscar.csv --label S3-partial-r1; wait
```

## Passo 8 — S4 rodada 1 (migração fria) (iGPU no mesmo host)
- [ ] feito

Antes: no **peach terminal 2**, Ctrl+C no runtime B. Conferir no terminal 4:
```
hostname
ss -ltnp | grep 18090 || echo "18090 livre"
```
luigi (root):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client
./target/release/client 721000 6 input_image2.bin 200.18.102.33:8050 --warmup 20 --reps 2500 --csv tmig_ufscar.csv --label S4-cold-r1 --listen 0.0.0.0:9000
```
peach terminal 4 (root):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
taskset -c 0,2,4,6,12,14 python3 tmig_ctl.py --mode cold --model 6 --a 200.18.102.33:18080 --b 200.18.102.33:18090 --sys 200.18.102.33:9999 --b-icd /usr/share/vulkan/icd.d/intel_icd.json --log tmig_ufscar.csv --label S4-cold-r1 & sleep 30; /root/venv_ort/bin/python3 prio_app.py --seconds 60 --n 1024 --csv prio_ufscar.csv --label S4-cold-r1; wait
```
Depois do S4: subir de novo o runtime B no **peach terminal 2** (mesmo comando do passo 4) antes da rodada 2.

## Passo 9 — S1 rodada 2 (iGPU no mesmo host)
- [ ] feito

luigi (root):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client
./target/release/client 724000 6 input_image2.bin 200.18.102.33:8050 --warmup 20 --reps 2500 --csv tmig_ufscar.csv --label S1-off-r2 --listen 0.0.0.0:9000
```
peach terminal 4 (root):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
python3 tmig_ctl.py --mode off --model 6 --a 200.18.102.33:18080 --b 200.18.102.33:18090 --sys 200.18.102.33:9999 --log tmig_ufscar.csv --label S1-off-r2 & sleep 30; /root/venv_ort/bin/python3 prio_app.py --seconds 60 --n 1024 --csv prio_ufscar.csv --label S1-off-r2; wait
```

## Passo 10 — S2 rodada 2 (iGPU no mesmo host)
- [ ] feito

luigi (root):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client
./target/release/client 727000 6 input_image2.bin 200.18.102.33:8050 --warmup 20 --reps 2500 --csv tmig_ufscar.csv --label S2-full-r2 --listen 0.0.0.0:9000
```
peach terminal 4 (root):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
python3 tmig_ctl.py --mode full --model 6 --a 200.18.102.33:18080 --b 200.18.102.33:18090 --sys 200.18.102.33:9999 --log tmig_ufscar.csv --label S2-full-r2 & sleep 30; /root/venv_ort/bin/python3 prio_app.py --seconds 60 --n 1024 --csv prio_ufscar.csv --label S2-full-r2; wait
```

## Passo 11 — S3 rodada 2 (iGPU no mesmo host)
- [ ] feito

luigi (root):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client
./target/release/client 730000 6 input_image2.bin 200.18.102.33:8050 --warmup 20 --reps 2500 --csv tmig_ufscar.csv --label S3-partial-r2 --listen 0.0.0.0:9000
```
peach terminal 4 (root):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
python3 tmig_ctl.py --mode partial --k 19 --model 6 --a 200.18.102.33:18080 --b 200.18.102.33:18090 --sys 200.18.102.33:9999 --log tmig_ufscar.csv --label S3-partial-r2 & sleep 30; /root/venv_ort/bin/python3 prio_app.py --seconds 60 --n 1024 --csv prio_ufscar.csv --label S3-partial-r2; wait
```

## Passo 12 — S4 rodada 2 (iGPU no mesmo host)
- [ ] feito

Antes: **peach terminal 2**, Ctrl+C no runtime B; conferir no terminal 4:
```
hostname
ss -ltnp | grep 18090 || echo "18090 livre"
```
luigi (root):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client
./target/release/client 733000 6 input_image2.bin 200.18.102.33:8050 --warmup 20 --reps 2500 --csv tmig_ufscar.csv --label S4-cold-r2 --listen 0.0.0.0:9000
```
peach terminal 4 (root):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
taskset -c 0,2,4,6,12,14 python3 tmig_ctl.py --mode cold --model 6 --a 200.18.102.33:18080 --b 200.18.102.33:18090 --sys 200.18.102.33:9999 --b-icd /usr/share/vulkan/icd.d/intel_icd.json --log tmig_ufscar.csv --label S4-cold-r2 & sleep 30; /root/venv_ort/bin/python3 prio_app.py --seconds 60 --n 1024 --csv prio_ufscar.csv --label S4-cold-r2; wait
```

## Passo 13 — S0d: inferência toda na RTX 4050 do notebook, pela rede
- [ ] feito

peach terminal 4 (root):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
python3 cut_ctl.py apply 6 19 200.18.102.19:18080 200.18.102.19:18080 --sys 200.18.102.33:9999,200.18.102.19:9999
```
luigi (root), logo depois:
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client
./target/release/client 736000 6 input_image2.bin 200.18.102.33:8050 --warmup 10 --reps 400 --csv tmig_ufscar.csv --label S0d-RTX4050-rede --listen 0.0.0.0:9000
```
peach terminal 4 (root), depois que o cliente terminar:
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
python3 cut_ctl.py apply 6 none --sys 200.18.102.33:9999,200.18.102.19:9999
```

## Passo 14 — Rede, rodada 1: migração total para a RTX 4050
- [ ] feito

luigi (root):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client
./target/release/client 737000 6 input_image2.bin 200.18.102.33:8050 --warmup 20 --reps 2500 --csv tmig_ufscar.csv --label N1-rede-full-r1 --listen 0.0.0.0:9000
```
peach terminal 4 (root):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
python3 tmig_ctl.py --mode full --model 6 --a 200.18.102.33:18080 --b 200.18.102.19:18080 --sys 200.18.102.33:9999,200.18.102.19:9999 --log tmig_ufscar.csv --label N1-rede-full-r1 & sleep 30; /root/venv_ort/bin/python3 prio_app.py --seconds 60 --n 1024 --csv prio_ufscar.csv --label N1-rede-full-r1; wait
```

## Passo 15 — Rede, rodada 1: alívio parcial (1..19 na RTX 4050)
- [ ] feito

luigi (root):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client
./target/release/client 740000 6 input_image2.bin 200.18.102.33:8050 --warmup 20 --reps 2500 --csv tmig_ufscar.csv --label N2-rede-partial-r1 --listen 0.0.0.0:9000
```
peach terminal 4 (root):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
python3 tmig_ctl.py --mode partial --k 19 --model 6 --a 200.18.102.33:18080 --b 200.18.102.19:18080 --sys 200.18.102.33:9999,200.18.102.19:9999 --log tmig_ufscar.csv --label N2-rede-partial-r1 & sleep 30; /root/venv_ort/bin/python3 prio_app.py --seconds 60 --n 1024 --csv prio_ufscar.csv --label N2-rede-partial-r1; wait
```

## Passo 16 — Rede, rodada 2: migração total para a RTX 4050
- [ ] feito

luigi (root):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client
./target/release/client 743000 6 input_image2.bin 200.18.102.33:8050 --warmup 20 --reps 2500 --csv tmig_ufscar.csv --label N1-rede-full-r2 --listen 0.0.0.0:9000
```
peach terminal 4 (root):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
python3 tmig_ctl.py --mode full --model 6 --a 200.18.102.33:18080 --b 200.18.102.19:18080 --sys 200.18.102.33:9999,200.18.102.19:9999 --log tmig_ufscar.csv --label N1-rede-full-r2 & sleep 30; /root/venv_ort/bin/python3 prio_app.py --seconds 60 --n 1024 --csv prio_ufscar.csv --label N1-rede-full-r2; wait
```

## Passo 17 — Rede, rodada 2: alívio parcial (1..19 na RTX 4050)
- [ ] feito

luigi (root):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client
./target/release/client 746000 6 input_image2.bin 200.18.102.33:8050 --warmup 20 --reps 2500 --csv tmig_ufscar.csv --label N2-rede-partial-r2 --listen 0.0.0.0:9000
```
peach terminal 4 (root):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
python3 tmig_ctl.py --mode partial --k 19 --model 6 --a 200.18.102.33:18080 --b 200.18.102.19:18080 --sys 200.18.102.33:9999,200.18.102.19:9999 --log tmig_ufscar.csv --label N2-rede-partial-r2 & sleep 30; /root/venv_ort/bin/python3 prio_app.py --seconds 60 --n 1024 --csv prio_ufscar.csv --label N2-rede-partial-r2; wait
```

## Passo 18 — Fim no notebook (parar sys, soltar clocks)
- [ ] feito

Notebook: Ctrl+C no terminal N-1 (sys). Depois, no notebook N-2 (root):
```
hostname
pkill -f "release/runtime"; pkill -f "target/release/sys"
nvidia-smi -rgc; nvidia-smi -rmc
echo powersave | tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
```
(Os CSVs da parte de rede ficam nos mesmos arquivos do peach e do luigi; o passo 19 coleta tudo.)

## Passo 19 — Fim no peach e no luigi + coleta no notebook
- [ ] feito

Peach: Ctrl+C nos terminais T1 (sys), T2 (se o B estiver no ar) e T3 (handler). Depois, no peach T4 (root):
```
hostname
pkill -f "release/runtime"; pkill -f "target/release/sys"
nvidia-smi -rgc
echo powersave | tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
docker start $(cat /tmp/docker_tmig.txt)
docker ps --format '{{.Names}}'
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
tar czf /tmp/tmig_peach.tgz tmig_ufscar.csv prio_ufscar.csv tmig_runtimeB_S4-cold-r1.log tmig_runtimeB_S4-cold-r2.log receiver_logs_28080.jsonl
ls -la /tmp/tmig_peach.tgz
```
luigi, como root:
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client
tar czf /tmp/tmig_luigi.tgz tmig_ufscar.csv
ls -la /tmp/tmig_luigi.tgz
```
Notebook, como `guimvmatos`:
```
hostname
mkdir -p /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client/tmig_1511
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client/tmig_1511
scp superpeach:/tmp/tmig_peach.tgz .
scp superluigi:/tmp/tmig_luigi.tgz .
tar xzf tmig_peach.tgz && tar xzf tmig_luigi.tgz && ls -la
```
(Se o scp do peach pedir permissão por o arquivo ser do root: no peach `chmod 644 /tmp/tmig_peach.tgz`; no luigi `chmod 644 /tmp/tmig_luigi.tgz`.)
