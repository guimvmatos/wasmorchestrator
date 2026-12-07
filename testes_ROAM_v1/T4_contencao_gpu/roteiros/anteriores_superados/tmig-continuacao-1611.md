# T-MIG — continuação (depois do passo 17 do roteiro único) — 16/11

**Só este arquivo a partir de agora.** Passos A1 a A15 na ordem. Peach T1 (sys), T2 (iGPU) e T3 (handler) continuam rodando como estão. Nos testes com cliente: **primeiro o luigi, depois o peach T4**; esperar o cliente terminar antes do próximo.

**Novo:** os passos A10–A13 usam o gatilho `--trigger gpu`: o controlador não lê o sinal da aplicação; ele detecta pelo driver (`nvidia-smi`) que outro processo entrou na T1000 e decide sozinho. Log da parte de rede/detecção: `tmig_rede_1611.csv`.

## A1 — notebook, como guimvmatos — publicar o controlador novo (gatilho por GPU)
- [ ] feito

```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator
md5sum resnet/sys_test/tmig_ctl.py
git add resnet/sys_test/tmig_ctl.py
git commit -m "T-MIG: gatilho --trigger gpu (detecta outro processo na GPU pelo nvidia-smi)"
git push
```
md5 esperado: `8d3b307e…`.

## A2 — peach T4, root — atualizar
- [ ] feito

```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator
sudo -u guimvmatos git pull
md5sum /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test/tmig_ctl.py
```
md5 esperado: `8d3b307e…`.

## A3 — notebook N-1, root — subir o sys do notebook na RTX 4050 (deixar rodando)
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

## A4 — peach T4, root — conferir que tudo está no ar
- [ ] feito

```
hostname
nc -zv 200.18.102.33 18080; nc -zv 200.18.102.33 8050; nc -zv 200.18.102.19 18080; nc -zv 200.18.102.19 9999
ss -ltnp | grep 18090 || echo "18090 livre: subir o runtime B no peach T2 (passo 3 do roteiro único)"
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
python3 cut_ctl.py show --sys 200.18.102.33:9999,200.18.102.19:9999
```
Os `nc` têm que dizer `succeeded`. O 18090 (iGPU) precisa estar no ar para os passos 10 e 11.

## A5 — S0d — inferência toda na RTX 4050 do notebook, pela rede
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

## A6 — Rede, rodada 1 — migração total para a RTX 4050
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
python3 tmig_ctl.py --mode full --model 6 --a 200.18.102.33:18080 --b 200.18.102.19:18080 --sys 200.18.102.33:9999,200.18.102.19:9999 --log tmig_rede_1611.csv --label N1-rede-full-r1 & sleep 30; /root/venv_ort/bin/python3 prio_app.py --seconds 60 --n 1024 --csv prio_1611.csv --label N1-rede-full-r1; wait
```

## A7 — Rede, rodada 1 — alívio parcial (1..19 na RTX 4050)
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
python3 tmig_ctl.py --mode partial --k 19 --model 6 --a 200.18.102.33:18080 --b 200.18.102.19:18080 --sys 200.18.102.33:9999,200.18.102.19:9999 --log tmig_rede_1611.csv --label N2-rede-partial-r1 & sleep 30; /root/venv_ort/bin/python3 prio_app.py --seconds 60 --n 1024 --csv prio_1611.csv --label N2-rede-partial-r1; wait
```

## A8 — Rede, rodada 2 — migração total para a RTX 4050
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
python3 tmig_ctl.py --mode full --model 6 --a 200.18.102.33:18080 --b 200.18.102.19:18080 --sys 200.18.102.33:9999,200.18.102.19:9999 --log tmig_rede_1611.csv --label N1-rede-full-r2 & sleep 30; /root/venv_ort/bin/python3 prio_app.py --seconds 60 --n 1024 --csv prio_1611.csv --label N1-rede-full-r2; wait
```

## A9 — Rede, rodada 2 — alívio parcial (1..19 na RTX 4050)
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
python3 tmig_ctl.py --mode partial --k 19 --model 6 --a 200.18.102.33:18080 --b 200.18.102.19:18080 --sys 200.18.102.33:9999,200.18.102.19:9999 --log tmig_rede_1611.csv --label N2-rede-partial-r2 & sleep 30; /root/venv_ort/bin/python3 prio_app.py --seconds 60 --n 1024 --csv prio_1611.csv --label N2-rede-partial-r2; wait
```

## A10 — Detecção pela GPU — migração total para iGPU Intel (mesmo host), rodada 1
- [ ] feito

**luigi, root** (primeiro):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client
./target/release/client 789000 6 input_image2.bin 200.18.102.33:8050 --warmup 20 --reps 2500 --csv tmig_1611.csv --label G1-gpudetect-iGPU-r1 --listen 0.0.0.0:9000
```
**peach T4, root** (logo em seguida, em até ~2 s):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
python3 tmig_ctl.py --mode full --trigger gpu --poll-ms 50 --model 6 --a 200.18.102.33:18080 --b 200.18.102.33:18090 --sys 200.18.102.33:9999 --log tmig_rede_1611.csv --label G1-gpudetect-iGPU-r1 & sleep 30; /root/venv_ort/bin/python3 prio_app.py --seconds 60 --n 1024 --csv prio_1611.csv --label G1-gpudetect-iGPU-r1; wait
```

## A11 — Detecção pela GPU — migração total para RTX 4050 (rede), rodada 1
- [ ] feito

**luigi, root** (primeiro):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client
./target/release/client 792000 6 input_image2.bin 200.18.102.33:8050 --warmup 20 --reps 2500 --csv tmig_1611.csv --label G2-gpudetect-rede-r1 --listen 0.0.0.0:9000
```
**peach T4, root** (logo em seguida, em até ~2 s):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
python3 tmig_ctl.py --mode full --trigger gpu --poll-ms 50 --model 6 --a 200.18.102.33:18080 --b 200.18.102.19:18080 --sys 200.18.102.33:9999,200.18.102.19:9999 --log tmig_rede_1611.csv --label G2-gpudetect-rede-r1 & sleep 30; /root/venv_ort/bin/python3 prio_app.py --seconds 60 --n 1024 --csv prio_1611.csv --label G2-gpudetect-rede-r1; wait
```

## A12 — Detecção pela GPU — migração total para iGPU Intel (mesmo host), rodada 2
- [ ] feito

**luigi, root** (primeiro):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client
./target/release/client 795000 6 input_image2.bin 200.18.102.33:8050 --warmup 20 --reps 2500 --csv tmig_1611.csv --label G1-gpudetect-iGPU-r2 --listen 0.0.0.0:9000
```
**peach T4, root** (logo em seguida, em até ~2 s):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
python3 tmig_ctl.py --mode full --trigger gpu --poll-ms 50 --model 6 --a 200.18.102.33:18080 --b 200.18.102.33:18090 --sys 200.18.102.33:9999 --log tmig_rede_1611.csv --label G1-gpudetect-iGPU-r2 & sleep 30; /root/venv_ort/bin/python3 prio_app.py --seconds 60 --n 1024 --csv prio_1611.csv --label G1-gpudetect-iGPU-r2; wait
```

## A13 — Detecção pela GPU — migração total para RTX 4050 (rede), rodada 2
- [ ] feito

**luigi, root** (primeiro):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client
./target/release/client 798000 6 input_image2.bin 200.18.102.33:8050 --warmup 20 --reps 2500 --csv tmig_1611.csv --label G2-gpudetect-rede-r2 --listen 0.0.0.0:9000
```
**peach T4, root** (logo em seguida, em até ~2 s):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
python3 tmig_ctl.py --mode full --trigger gpu --poll-ms 50 --model 6 --a 200.18.102.33:18080 --b 200.18.102.19:18080 --sys 200.18.102.33:9999,200.18.102.19:9999 --log tmig_rede_1611.csv --label G2-gpudetect-rede-r2 & sleep 30; /root/venv_ort/bin/python3 prio_app.py --seconds 60 --n 1024 --csv prio_1611.csv --label G2-gpudetect-rede-r2; wait
```

## A14 — Fim — notebook
- [ ] feito

Ctrl+C no **notebook N-1**. Depois, **notebook N-2, root:**
```
hostname
pkill -f "release/runtime"; pkill -f "target/release/sys"
nvidia-smi -rgc; nvidia-smi -rmc
echo powersave | tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
```

## A15 — Fim — peach, luigi e coleta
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
tar czf /tmp/tmig_peach.tgz tmig_1611.csv tmig_rede_1611.csv prio_1611.csv tmig_runtimeB_S4-cold-r1.log tmig_runtimeB_S4-cold-r2.log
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
