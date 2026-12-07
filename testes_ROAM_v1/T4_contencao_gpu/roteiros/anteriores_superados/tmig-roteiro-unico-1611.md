# T-MIG — roteiro único, do zero (16/11)

**Só este arquivo.** Passos na ordem, de 1 a 24. Cada bloco diz a máquina, o terminal e se é root. Nos testes com cliente: **primeiro o luigi, depois o peach T4**; esperar o cliente terminar antes do passo seguinte.

**Terminais:** peach T1 = sys · T2 = iGPU · T3 = handler · T4 = comandos · luigi = cliente · notebook N-1 = sys · N-2 = comandos.

**Arquivos novos de hoje** (para não misturar com o que rodou antes): `tmig_1611.csv` (luigi e peach) e `prio_1611.csv` (peach). Ids 750000–788999.

## Passo 1 — peach T1, root — limpar e travar clocks
- [ ] feito

**Antes:** Ctrl+C em tudo que estiver rodando (peach T1, T2, T3 e notebook N-1).

```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
pkill -f "release/runtime"; pkill -f "target/release/sys"; pkill -f "release/client 8050"
rm -f /tmp/prio.pid
echo performance | tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor > /dev/null
nvidia-smi -pm 1; nvidia-smi -lgc 2100,2100
docker ps -q
md5sum tmig_ctl.py prio_app.py cut_ctl.py
```
Conferir: `docker ps -q` vazio (containers parados); md5 `1c2194e5…`, `b42e736f…`, `3f11c24c…`.

## Passo 2 — peach T1, root — sys com o grupo A na T1000 (deixar rodando)
- [ ] feito

```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
python3 fase3_table.py init 1 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24
source /root/.cargo/env
taskset -c 0,2,4,6,12,14 cargo run --release -- 1 200.18.102.33
```
Esperar `Grupo 0 no ar em 200.18.102.33:18080`.

## Passo 3 — peach T2, root — grupo B na iGPU Intel (deixar rodando)
- [ ] feito

```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/intel_icd.json taskset -c 0,2,4,6,12,14 ../../wasi-gfx-runtime/target/release/runtime --wasm kernel_0_gpu.wasm --port 18090 --ip 200.18.102.33
```

## Passo 4 — peach T3, root — handler (deixar rodando)
- [ ] feito

```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/components/handler
./target/release/client 8050 0.0.0.0
```

## Passo 5 — notebook N-1, root — sys do notebook na RTX 4050 (deixar rodando)
- [ ] feito

```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
pkill -f "release/runtime"; pkill -f "target/release/sys"
nvidia-smi -pm 1; nvidia-smi -lgc 3105,3105; nvidia-smi -lmc 8001,8001
python3 fase3_table.py init 2 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24
source /root/.cargo/env
cargo run --release -- 2 200.18.102.19
```
Esperar `Grupo 0 no ar em 200.18.102.19:18080`.

## Passo 6 — peach T4, root — conferir que tudo está no ar
- [ ] feito

```
hostname
nc -zv 200.18.102.33 18080; nc -zv 200.18.102.33 18090; nc -zv 200.18.102.33 8050; nc -zv 200.18.102.19 18080; nc -zv 200.18.102.19 9999
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
python3 cut_ctl.py show --sys 200.18.102.33:9999,200.18.102.19:9999
date +%s.%3N
```
Todos os `nc` têm que dizer `succeeded`. Se algum falhar, parar e me mandar.

## Passo 7 — S0a — inferência sozinha na T1000
- [ ] feito

**luigi, root** (primeiro):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client
./target/release/client 750000 6 input_image2.bin 200.18.102.33:8050 --warmup 20 --reps 600 --csv tmig_1611.csv --label S0a-T1000 --listen 0.0.0.0:9000
```
No luigi, logo antes: `date +%s.%3N` (desvio de relógio). Esperado: mediana ~44–50 ms.

## Passo 8 — S0b — inferência sozinha na iGPU Intel
- [ ] feito

**peach T4, root** (primeiro, mover tudo para a iGPU):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
python3 cut_ctl.py apply 6 19 200.18.102.33:18090 200.18.102.33:18090 --sys 200.18.102.33:9999
```
**luigi, root** (primeiro):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client
./target/release/client 751000 6 input_image2.bin 200.18.102.33:8050 --warmup 5 --reps 200 --csv tmig_1611.csv --label S0b-iGPU --listen 0.0.0.0:9000
```
**peach T4, root** (depois que o cliente terminar, voltar para a T1000):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
python3 cut_ctl.py apply 6 none --sys 200.18.102.33:9999
```
Esperado: mediana ~270 ms.

## Passo 9 — S0c — aplicação prioritária sozinha na T1000
- [ ] feito

**peach T4, root:**
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
/root/venv_ort/bin/python3 prio_app.py --seconds 30 --n 1024 --csv prio_1611.csv --label S0c-sozinha
```
Esperado: ~99 matmul/s.

## Passo 10 — S1 rodada 1 — sem migrar (dividem a T1000)
- [ ] feito

**luigi, root** (primeiro):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client
./target/release/client 752000 6 input_image2.bin 200.18.102.33:8050 --warmup 20 --reps 2500 --csv tmig_1611.csv --label S1-off-r1 --listen 0.0.0.0:9000
```
**peach T4, root** (logo em seguida, em até ~2 s):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
python3 tmig_ctl.py --mode off --model 6 --a 200.18.102.33:18080 --b 200.18.102.33:18090 --sys 200.18.102.33:9999 --log tmig_1611.csv --label S1-off-r1 & sleep 30; /root/venv_ort/bin/python3 prio_app.py --seconds 60 --n 1024 --csv prio_1611.csv --label S1-off-r1; wait
```

## Passo 11 — S2 rodada 1 — migração total para a iGPU Intel
- [ ] feito

**luigi, root** (primeiro):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client
./target/release/client 755000 6 input_image2.bin 200.18.102.33:8050 --warmup 20 --reps 2500 --csv tmig_1611.csv --label S2-full-r1 --listen 0.0.0.0:9000
```
**peach T4, root** (logo em seguida, em até ~2 s):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
python3 tmig_ctl.py --mode full --model 6 --a 200.18.102.33:18080 --b 200.18.102.33:18090 --sys 200.18.102.33:9999 --log tmig_1611.csv --label S2-full-r1 & sleep 30; /root/venv_ort/bin/python3 prio_app.py --seconds 60 --n 1024 --csv prio_1611.csv --label S2-full-r1; wait
```

## Passo 12 — S3 rodada 1 — alívio parcial (passos 1..19 na iGPU)
- [ ] feito

**luigi, root** (primeiro):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client
./target/release/client 758000 6 input_image2.bin 200.18.102.33:8050 --warmup 20 --reps 2500 --csv tmig_1611.csv --label S3-partial-r1 --listen 0.0.0.0:9000
```
**peach T4, root** (logo em seguida, em até ~2 s):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
python3 tmig_ctl.py --mode partial --k 19 --model 6 --a 200.18.102.33:18080 --b 200.18.102.33:18090 --sys 200.18.102.33:9999 --log tmig_1611.csv --label S3-partial-r1 & sleep 30; /root/venv_ort/bin/python3 prio_app.py --seconds 60 --n 1024 --csv prio_1611.csv --label S3-partial-r1; wait
```

## Passo 13 — S4 rodada 1 — migração fria (sobe o runtime da iGPU na hora)
- [ ] feito

**Antes:** no **peach T2**, Ctrl+C no runtime B. Depois, **peach T4, root:**
```
hostname
ss -ltnp | grep 18090 || echo "18090 livre"
```
**luigi, root** (primeiro):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client
./target/release/client 761000 6 input_image2.bin 200.18.102.33:8050 --warmup 20 --reps 2500 --csv tmig_1611.csv --label S4-cold-r1 --listen 0.0.0.0:9000
```
**peach T4, root** (logo em seguida, em até ~2 s):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
taskset -c 0,2,4,6,12,14 python3 tmig_ctl.py --mode cold --b-icd /usr/share/vulkan/icd.d/intel_icd.json --model 6 --a 200.18.102.33:18080 --b 200.18.102.33:18090 --sys 200.18.102.33:9999 --log tmig_1611.csv --label S4-cold-r1 & sleep 30; /root/venv_ort/bin/python3 prio_app.py --seconds 60 --n 1024 --csv prio_1611.csv --label S4-cold-r1; wait
```
**Depois do S4:** no **peach T2**, subir de novo o runtime B (mesmo comando do passo 3).

## Passo 14 — S1 rodada 2 — sem migrar (dividem a T1000)
- [ ] feito

**luigi, root** (primeiro):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client
./target/release/client 764000 6 input_image2.bin 200.18.102.33:8050 --warmup 20 --reps 2500 --csv tmig_1611.csv --label S1-off-r2 --listen 0.0.0.0:9000
```
**peach T4, root** (logo em seguida, em até ~2 s):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
python3 tmig_ctl.py --mode off --model 6 --a 200.18.102.33:18080 --b 200.18.102.33:18090 --sys 200.18.102.33:9999 --log tmig_1611.csv --label S1-off-r2 & sleep 30; /root/venv_ort/bin/python3 prio_app.py --seconds 60 --n 1024 --csv prio_1611.csv --label S1-off-r2; wait
```

## Passo 15 — S2 rodada 2 — migração total para a iGPU Intel
- [ ] feito

**luigi, root** (primeiro):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client
./target/release/client 767000 6 input_image2.bin 200.18.102.33:8050 --warmup 20 --reps 2500 --csv tmig_1611.csv --label S2-full-r2 --listen 0.0.0.0:9000
```
**peach T4, root** (logo em seguida, em até ~2 s):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
python3 tmig_ctl.py --mode full --model 6 --a 200.18.102.33:18080 --b 200.18.102.33:18090 --sys 200.18.102.33:9999 --log tmig_1611.csv --label S2-full-r2 & sleep 30; /root/venv_ort/bin/python3 prio_app.py --seconds 60 --n 1024 --csv prio_1611.csv --label S2-full-r2; wait
```

## Passo 16 — S3 rodada 2 — alívio parcial (passos 1..19 na iGPU)
- [ ] feito

**luigi, root** (primeiro):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client
./target/release/client 770000 6 input_image2.bin 200.18.102.33:8050 --warmup 20 --reps 2500 --csv tmig_1611.csv --label S3-partial-r2 --listen 0.0.0.0:9000
```
**peach T4, root** (logo em seguida, em até ~2 s):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
python3 tmig_ctl.py --mode partial --k 19 --model 6 --a 200.18.102.33:18080 --b 200.18.102.33:18090 --sys 200.18.102.33:9999 --log tmig_1611.csv --label S3-partial-r2 & sleep 30; /root/venv_ort/bin/python3 prio_app.py --seconds 60 --n 1024 --csv prio_1611.csv --label S3-partial-r2; wait
```

## Passo 17 — S4 rodada 2 — migração fria (sobe o runtime da iGPU na hora)
- [ ] feito

**Antes:** no **peach T2**, Ctrl+C no runtime B. Depois, **peach T4, root:**
```
hostname
ss -ltnp | grep 18090 || echo "18090 livre"
```
**luigi, root** (primeiro):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client
./target/release/client 773000 6 input_image2.bin 200.18.102.33:8050 --warmup 20 --reps 2500 --csv tmig_1611.csv --label S4-cold-r2 --listen 0.0.0.0:9000
```
**peach T4, root** (logo em seguida, em até ~2 s):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
taskset -c 0,2,4,6,12,14 python3 tmig_ctl.py --mode cold --b-icd /usr/share/vulkan/icd.d/intel_icd.json --model 6 --a 200.18.102.33:18080 --b 200.18.102.33:18090 --sys 200.18.102.33:9999 --log tmig_1611.csv --label S4-cold-r2 & sleep 30; /root/venv_ort/bin/python3 prio_app.py --seconds 60 --n 1024 --csv prio_1611.csv --label S4-cold-r2; wait
```
**Depois do S4:** no **peach T2**, subir de novo o runtime B (mesmo comando do passo 3).

## Passo 18 — S0d — inferência toda na RTX 4050 do notebook, pela rede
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
./target/release/client 776000 6 input_image2.bin 200.18.102.33:8050 --warmup 10 --reps 400 --csv tmig_1611.csv --label S0d-RTX4050-rede --listen 0.0.0.0:9000
```
**peach T4, root** (depois que o cliente terminar):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
python3 cut_ctl.py apply 6 none --sys 200.18.102.33:9999,200.18.102.19:9999
```

## Passo 19 — Rede, rodada 1 — migração total para a RTX 4050
- [ ] feito

**luigi, root** (primeiro):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client
./target/release/client 777000 6 input_image2.bin 200.18.102.33:8050 --warmup 20 --reps 2500 --csv tmig_1611.csv --label N1-rede-full-r1 --listen 0.0.0.0:9000
```
**peach T4, root** (logo em seguida, em até ~2 s):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
python3 tmig_ctl.py --mode full --model 6 --a 200.18.102.33:18080 --b 200.18.102.19:18080 --sys 200.18.102.33:9999,200.18.102.19:9999 --log tmig_1611.csv --label N1-rede-full-r1 & sleep 30; /root/venv_ort/bin/python3 prio_app.py --seconds 60 --n 1024 --csv prio_1611.csv --label N1-rede-full-r1; wait
```

## Passo 20 — Rede, rodada 1 — alívio parcial (1..19 na RTX 4050)
- [ ] feito

**luigi, root** (primeiro):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client
./target/release/client 780000 6 input_image2.bin 200.18.102.33:8050 --warmup 20 --reps 2500 --csv tmig_1611.csv --label N2-rede-partial-r1 --listen 0.0.0.0:9000
```
**peach T4, root** (logo em seguida, em até ~2 s):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
python3 tmig_ctl.py --mode partial --k 19 --model 6 --a 200.18.102.33:18080 --b 200.18.102.19:18080 --sys 200.18.102.33:9999,200.18.102.19:9999 --log tmig_1611.csv --label N2-rede-partial-r1 & sleep 30; /root/venv_ort/bin/python3 prio_app.py --seconds 60 --n 1024 --csv prio_1611.csv --label N2-rede-partial-r1; wait
```

## Passo 21 — Rede, rodada 2 — migração total para a RTX 4050
- [ ] feito

**luigi, root** (primeiro):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client
./target/release/client 783000 6 input_image2.bin 200.18.102.33:8050 --warmup 20 --reps 2500 --csv tmig_1611.csv --label N1-rede-full-r2 --listen 0.0.0.0:9000
```
**peach T4, root** (logo em seguida, em até ~2 s):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
python3 tmig_ctl.py --mode full --model 6 --a 200.18.102.33:18080 --b 200.18.102.19:18080 --sys 200.18.102.33:9999,200.18.102.19:9999 --log tmig_1611.csv --label N1-rede-full-r2 & sleep 30; /root/venv_ort/bin/python3 prio_app.py --seconds 60 --n 1024 --csv prio_1611.csv --label N1-rede-full-r2; wait
```

## Passo 22 — Rede, rodada 2 — alívio parcial (1..19 na RTX 4050)
- [ ] feito

**luigi, root** (primeiro):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client
./target/release/client 786000 6 input_image2.bin 200.18.102.33:8050 --warmup 20 --reps 2500 --csv tmig_1611.csv --label N2-rede-partial-r2 --listen 0.0.0.0:9000
```
**peach T4, root** (logo em seguida, em até ~2 s):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
python3 tmig_ctl.py --mode partial --k 19 --model 6 --a 200.18.102.33:18080 --b 200.18.102.19:18080 --sys 200.18.102.33:9999,200.18.102.19:9999 --log tmig_1611.csv --label N2-rede-partial-r2 & sleep 30; /root/venv_ort/bin/python3 prio_app.py --seconds 60 --n 1024 --csv prio_1611.csv --label N2-rede-partial-r2; wait
```

## Passo 23 — Fim — notebook
- [ ] feito

Ctrl+C no **notebook N-1**. Depois, **notebook N-2, root:**
```
hostname
pkill -f "release/runtime"; pkill -f "target/release/sys"
nvidia-smi -rgc; nvidia-smi -rmc
echo powersave | tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
```

## Passo 24 — Fim — peach, luigi e coleta
- [ ] feito

Ctrl+C no **peach T1, T2 e T3**. Depois, **peach T4, root:**
```
hostname
pkill -f "release/runtime"; pkill -f "target/release/sys"
nvidia-smi -rgc
echo powersave | tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
docker start $(cat /tmp/docker_tmig.txt)
docker ps --format '{{.Names}}'
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
tar czf /tmp/tmig_peach.tgz tmig_1611.csv prio_1611.csv tmig_runtimeB_S4-cold-r1.log tmig_runtimeB_S4-cold-r2.log
chmod 644 /tmp/tmig_peach.tgz; ls -la /tmp/tmig_peach.tgz
```
**luigi, root:**
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client
tar czf /tmp/tmig_luigi.tgz tmig_1611.csv
chmod 644 /tmp/tmig_luigi.tgz; ls -la /tmp/tmig_luigi.tgz
```
**notebook, como guimvmatos:**
```
hostname
mkdir -p /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client/tmig_1611
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client/tmig_1611
scp superpeach:/tmp/tmig_peach.tgz .
scp superluigi:/tmp/tmig_luigi.tgz .
tar xzf tmig_peach.tgz && tar xzf tmig_luigi.tgz && ls -la
```
