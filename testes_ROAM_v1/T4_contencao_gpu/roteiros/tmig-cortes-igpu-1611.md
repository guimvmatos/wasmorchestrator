# T-MIG — iGPU e variação do corte, com reação rápida (16/11, v2)

**Só este arquivo** (substitui a v1). Passos C1 a C25, na ordem. Mesma montagem do T-MIG final (inferência R18F na T1000, cliente no luigi, app prioritário aos 30 s por 60 s). Nos cenários: **primeiro o luigi, depois o peach T4**; esperar o cliente terminar antes do próximo.

**O que mudou em relação ao T-MIG final:** (1) o sys consulta a porta de controle a cada 1 ms (era 50 ms): no lab, preparo ~1 ms e gravação ~2 ms; (2) a detecção usa a biblioteca NVML a cada 10 ms (antes `nvidia-smi` a cada 50 ms); (3) `--prestage`: a configuração de destino é preparada na partida e na detecção só se grava; (4) o app registra quando cria o contexto da GPU (mede o atraso real do detector); (5) referência do app sozinho por 60 s.

**Testes:** iGPU Intel (troca de fabricante, mesmo binário): total e cauda K=19; variação do corte para a RTX 4050: cauda fora K=10/19/28 e cabeça fora K=10/28. Tudo ×2.

**Terminais:** peach T1 = sys · T2 = iGPU · T3 = handler · T4 = comandos · luigi = cliente · notebook N-1 = sys · N-2 = comandos. Arquivos: `cortes_1611.csv` (luigi), `cortes_ctl_1611.csv` e `cortes_prio_1611.csv` (peach). Ids 839000–881999.

## C1 — notebook, como guimvmatos — publicar sys corrigido, controlador e app
- [ ] feito

```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator
md5sum resnet/sys_test/src/main.rs resnet/sys_test/tmig_ctl.py resnet/sys_test/prio_app.py
git add resnet/sys_test/src/main.rs resnet/sys_test/tmig_ctl.py resnet/sys_test/prio_app.py
git commit -m "sys: porta de controle consultada a cada 1 ms (era 50); T-MIG: gatilho NVML, --prestage, --dir; app registra a criação do contexto da GPU"
git push
```
md5 esperado: `6ea776ea…` (main.rs), `397d0bad…` (tmig_ctl.py), `487e2ef6…` (prio_app.py).

## C2 — peach T4, root — atualizar, instalar NVML, travar clocks, parar containers
- [ ] feito

```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator
sudo -u guimvmatos git pull
md5sum /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test/src/main.rs /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test/tmig_ctl.py /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test/prio_app.py
/root/venv_ort/bin/pip install nvidia-ml-py
pkill -f "release/runtime"; pkill -f "target/release/sys"; pkill -f "release/client 8050"
docker ps -q > /tmp/docker_tmig.txt; docker stop $(cat /tmp/docker_tmig.txt); docker ps -q
echo performance | tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor > /dev/null
nvidia-smi -pm 1; nvidia-smi -lgc 2100,2100
```
md5 iguais aos do C1; o último `docker ps -q` tem de voltar vazio.

## C3 — peach T1, root — sys (recompila com a correção) e grupo de GPU na T1000 (deixar rodando)
- [ ] feito

```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
python3 fase3_table.py init 1 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24
source /root/.cargo/env
taskset -c 0,2,4,6,12,14 cargo run --release -- 1 200.18.102.33
```
Vai aparecer `Compiling sys` (é a correção). Esperar `Grupo 0 no ar em 200.18.102.33:18080`.

## C4 — peach T2, root — o MESMO binário de GPU na iGPU Intel (deixar rodando)
- [ ] feito

```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
md5sum kernel_0_gpu.wasm
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/intel_icd.json taskset -c 0,2,4,6,12,14 ../../wasi-gfx-runtime/target/release/runtime --wasm kernel_0_gpu.wasm --port 18090 --ip 200.18.102.33
```

## C5 — peach T3, root — handler (deixar rodando)
- [ ] feito

```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/components/handler
./target/release/client 8050 0.0.0.0
```

## C6 — notebook N-1, root — sys do notebook (recompila com a correção) na RTX 4050 (deixar rodando até o fim)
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

## C7 — peach T4, root — conferir tudo, a detecção por NVML e o tempo de gravação
- [ ] feito

```
hostname
nc -zv 200.18.102.33 18080; nc -zv 200.18.102.33 18090; nc -zv 200.18.102.33 8050; nc -zv 200.18.102.19 18080; nc -zv 200.18.102.19 9999
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
python3 cut_ctl.py show --sys 200.18.102.33:9999,200.18.102.19:9999
/root/venv_ort/bin/python3 -c "import tmig_ctl as t; print('GPU tomada (antes):', t.gpu_taken_nvml_lib())"
/root/venv_ort/bin/python3 prio_app.py --seconds 4 --n 1024 --window 0.25 --csv /tmp/prio_check.csv --label check --pidfile /tmp/prio_check.pid & sleep 2; /root/venv_ort/bin/python3 -c "import tmig_ctl as t; print('GPU tomada (durante):', t.gpu_taken_nvml_lib())"; wait
python3 cut_ctl.py apply 6 19 200.18.102.33:18090 200.18.102.33:18080 --sys 200.18.102.33:9999
python3 cut_ctl.py apply 6 none --sys 200.18.102.33:9999
```
**Me mande a saída.** Esperado: todos os `nc` com `succeeded`; `GPU tomada (antes): False` e `(durante): True`; e o `cut_ctl apply` mostrando **preparo e gravação de poucos ms** (antes eram ~50 ms).

## C8 — Referência — app prioritário sozinho por 60 s (mesma duração dos cenários)
- [ ] feito

**peach T4, root:**
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
/root/venv_ort/bin/python3 prio_app.py --seconds 60 --n 1024 --window 0.25 --csv cortes_prio_1611.csv --label REF-prio-60s
```

## C9 — Referência — inferência sozinha na iGPU Intel
- [ ] feito

**peach T4, root** (primeiro):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
python3 cut_ctl.py apply 6 19 200.18.102.33:18090 200.18.102.33:18090 --sys 200.18.102.33:9999
```
**luigi, root** (primeiro):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client
./target/release/client 839000 6 input_image2.bin 200.18.102.33:8050 --warmup 5 --reps 200 --csv cortes_1611.csv --label REF-iGPU --listen 0.0.0.0:9000
```
**peach T4, root** (só DEPOIS que o cliente do luigi terminar — voltar tudo para a T1000):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
python3 cut_ctl.py apply 6 none --sys 200.18.102.33:9999
```

## C10 — iGPU, rodada 1 — tudo para a iGPU Intel (troca de fabricante)
- [ ] feito

**luigi, root** (primeiro):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client
./target/release/client 840000 6 input_image2.bin 200.18.102.33:8050 --warmup 20 --reps 1600 --csv cortes_1611.csv --label I-full-igpu-r1 --listen 0.0.0.0:9000
```
**peach T4, root** (logo em seguida, em até ~2 s):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
/root/venv_ort/bin/python3 tmig_ctl.py --trigger nvml --poll-ms 10 --prestage --mode full --model 6 --a 200.18.102.33:18080 --b 200.18.102.33:18090 --sys 200.18.102.33:9999 --log cortes_ctl_1611.csv --label I-full-igpu-r1 & sleep 30; /root/venv_ort/bin/python3 prio_app.py --seconds 60 --n 1024 --window 0.25 --csv cortes_prio_1611.csv --label I-full-igpu-r1; wait
```

## C11 — iGPU, rodada 2 — tudo para a iGPU Intel (troca de fabricante)
- [ ] feito

**luigi, root** (primeiro):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client
./target/release/client 843000 6 input_image2.bin 200.18.102.33:8050 --warmup 20 --reps 1600 --csv cortes_1611.csv --label I-full-igpu-r2 --listen 0.0.0.0:9000
```
**peach T4, root** (logo em seguida, em até ~2 s):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
/root/venv_ort/bin/python3 tmig_ctl.py --trigger nvml --poll-ms 10 --prestage --mode full --model 6 --a 200.18.102.33:18080 --b 200.18.102.33:18090 --sys 200.18.102.33:9999 --log cortes_ctl_1611.csv --label I-full-igpu-r2 & sleep 30; /root/venv_ort/bin/python3 prio_app.py --seconds 60 --n 1024 --window 0.25 --csv cortes_prio_1611.csv --label I-full-igpu-r2; wait
```

## C12 — iGPU, rodada 1 — corte 19, cauda (20..40) na iGPU
- [ ] feito

**luigi, root** (primeiro):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client
./target/release/client 846000 6 input_image2.bin 200.18.102.33:8050 --warmup 20 --reps 1800 --csv cortes_1611.csv --label I-tail19-igpu-r1 --listen 0.0.0.0:9000
```
**peach T4, root** (logo em seguida, em até ~2 s):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
/root/venv_ort/bin/python3 tmig_ctl.py --trigger nvml --poll-ms 10 --prestage --mode partial --k 19 --dir tail --model 6 --a 200.18.102.33:18080 --b 200.18.102.33:18090 --sys 200.18.102.33:9999 --log cortes_ctl_1611.csv --label I-tail19-igpu-r1 & sleep 30; /root/venv_ort/bin/python3 prio_app.py --seconds 60 --n 1024 --window 0.25 --csv cortes_prio_1611.csv --label I-tail19-igpu-r1; wait
```

## C13 — iGPU, rodada 2 — corte 19, cauda (20..40) na iGPU
- [ ] feito

**luigi, root** (primeiro):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client
./target/release/client 849000 6 input_image2.bin 200.18.102.33:8050 --warmup 20 --reps 1800 --csv cortes_1611.csv --label I-tail19-igpu-r2 --listen 0.0.0.0:9000
```
**peach T4, root** (logo em seguida, em até ~2 s):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
/root/venv_ort/bin/python3 tmig_ctl.py --trigger nvml --poll-ms 10 --prestage --mode partial --k 19 --dir tail --model 6 --a 200.18.102.33:18080 --b 200.18.102.33:18090 --sys 200.18.102.33:9999 --log cortes_ctl_1611.csv --label I-tail19-igpu-r2 & sleep 30; /root/venv_ort/bin/python3 prio_app.py --seconds 60 --n 1024 --window 0.25 --csv cortes_prio_1611.csv --label I-tail19-igpu-r2; wait
```

## C14 — Cortes, rodada 1 — tail K=10 (1..10 na T1000, 11..40 na RTX 4050)
- [ ] feito

**luigi, root** (primeiro):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client
./target/release/client 852000 6 input_image2.bin 200.18.102.33:8050 --warmup 20 --reps 2400 --csv cortes_1611.csv --label K-tail10-nb-r1 --listen 0.0.0.0:9000
```
**peach T4, root** (logo em seguida, em até ~2 s):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
/root/venv_ort/bin/python3 tmig_ctl.py --trigger nvml --poll-ms 10 --prestage --mode partial --k 10 --dir tail --model 6 --a 200.18.102.33:18080 --b 200.18.102.19:18080 --sys 200.18.102.33:9999,200.18.102.19:9999 --log cortes_ctl_1611.csv --label K-tail10-nb-r1 & sleep 30; /root/venv_ort/bin/python3 prio_app.py --seconds 60 --n 1024 --window 0.25 --csv cortes_prio_1611.csv --label K-tail10-nb-r1; wait
```

## C15 — Cortes, rodada 1 — tail K=19 (1..19 na T1000, 20..40 na RTX 4050)
- [ ] feito

**luigi, root** (primeiro):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client
./target/release/client 855000 6 input_image2.bin 200.18.102.33:8050 --warmup 20 --reps 2400 --csv cortes_1611.csv --label K-tail19-nb-r1 --listen 0.0.0.0:9000
```
**peach T4, root** (logo em seguida, em até ~2 s):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
/root/venv_ort/bin/python3 tmig_ctl.py --trigger nvml --poll-ms 10 --prestage --mode partial --k 19 --dir tail --model 6 --a 200.18.102.33:18080 --b 200.18.102.19:18080 --sys 200.18.102.33:9999,200.18.102.19:9999 --log cortes_ctl_1611.csv --label K-tail19-nb-r1 & sleep 30; /root/venv_ort/bin/python3 prio_app.py --seconds 60 --n 1024 --window 0.25 --csv cortes_prio_1611.csv --label K-tail19-nb-r1; wait
```

## C16 — Cortes, rodada 1 — tail K=28 (1..28 na T1000, 29..40 na RTX 4050)
- [ ] feito

**luigi, root** (primeiro):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client
./target/release/client 858000 6 input_image2.bin 200.18.102.33:8050 --warmup 20 --reps 2400 --csv cortes_1611.csv --label K-tail28-nb-r1 --listen 0.0.0.0:9000
```
**peach T4, root** (logo em seguida, em até ~2 s):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
/root/venv_ort/bin/python3 tmig_ctl.py --trigger nvml --poll-ms 10 --prestage --mode partial --k 28 --dir tail --model 6 --a 200.18.102.33:18080 --b 200.18.102.19:18080 --sys 200.18.102.33:9999,200.18.102.19:9999 --log cortes_ctl_1611.csv --label K-tail28-nb-r1 & sleep 30; /root/venv_ort/bin/python3 prio_app.py --seconds 60 --n 1024 --window 0.25 --csv cortes_prio_1611.csv --label K-tail28-nb-r1; wait
```

## C17 — Cortes, rodada 1 — head K=10 (1..10 na RTX 4050, 11..40 na T1000)
- [ ] feito

**luigi, root** (primeiro):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client
./target/release/client 861000 6 input_image2.bin 200.18.102.33:8050 --warmup 20 --reps 2400 --csv cortes_1611.csv --label K-head10-nb-r1 --listen 0.0.0.0:9000
```
**peach T4, root** (logo em seguida, em até ~2 s):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
/root/venv_ort/bin/python3 tmig_ctl.py --trigger nvml --poll-ms 10 --prestage --mode partial --k 10 --dir head --model 6 --a 200.18.102.33:18080 --b 200.18.102.19:18080 --sys 200.18.102.33:9999,200.18.102.19:9999 --log cortes_ctl_1611.csv --label K-head10-nb-r1 & sleep 30; /root/venv_ort/bin/python3 prio_app.py --seconds 60 --n 1024 --window 0.25 --csv cortes_prio_1611.csv --label K-head10-nb-r1; wait
```

## C18 — Cortes, rodada 1 — head K=28 (1..28 na RTX 4050, 29..40 na T1000)
- [ ] feito

**luigi, root** (primeiro):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client
./target/release/client 864000 6 input_image2.bin 200.18.102.33:8050 --warmup 20 --reps 2400 --csv cortes_1611.csv --label K-head28-nb-r1 --listen 0.0.0.0:9000
```
**peach T4, root** (logo em seguida, em até ~2 s):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
/root/venv_ort/bin/python3 tmig_ctl.py --trigger nvml --poll-ms 10 --prestage --mode partial --k 28 --dir head --model 6 --a 200.18.102.33:18080 --b 200.18.102.19:18080 --sys 200.18.102.33:9999,200.18.102.19:9999 --log cortes_ctl_1611.csv --label K-head28-nb-r1 & sleep 30; /root/venv_ort/bin/python3 prio_app.py --seconds 60 --n 1024 --window 0.25 --csv cortes_prio_1611.csv --label K-head28-nb-r1; wait
```

## C19 — Cortes, rodada 2 — tail K=10 (1..10 na T1000, 11..40 na RTX 4050)
- [ ] feito

**luigi, root** (primeiro):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client
./target/release/client 867000 6 input_image2.bin 200.18.102.33:8050 --warmup 20 --reps 2400 --csv cortes_1611.csv --label K-tail10-nb-r2 --listen 0.0.0.0:9000
```
**peach T4, root** (logo em seguida, em até ~2 s):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
/root/venv_ort/bin/python3 tmig_ctl.py --trigger nvml --poll-ms 10 --prestage --mode partial --k 10 --dir tail --model 6 --a 200.18.102.33:18080 --b 200.18.102.19:18080 --sys 200.18.102.33:9999,200.18.102.19:9999 --log cortes_ctl_1611.csv --label K-tail10-nb-r2 & sleep 30; /root/venv_ort/bin/python3 prio_app.py --seconds 60 --n 1024 --window 0.25 --csv cortes_prio_1611.csv --label K-tail10-nb-r2; wait
```

## C20 — Cortes, rodada 2 — tail K=19 (1..19 na T1000, 20..40 na RTX 4050)
- [ ] feito

**luigi, root** (primeiro):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client
./target/release/client 870000 6 input_image2.bin 200.18.102.33:8050 --warmup 20 --reps 2400 --csv cortes_1611.csv --label K-tail19-nb-r2 --listen 0.0.0.0:9000
```
**peach T4, root** (logo em seguida, em até ~2 s):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
/root/venv_ort/bin/python3 tmig_ctl.py --trigger nvml --poll-ms 10 --prestage --mode partial --k 19 --dir tail --model 6 --a 200.18.102.33:18080 --b 200.18.102.19:18080 --sys 200.18.102.33:9999,200.18.102.19:9999 --log cortes_ctl_1611.csv --label K-tail19-nb-r2 & sleep 30; /root/venv_ort/bin/python3 prio_app.py --seconds 60 --n 1024 --window 0.25 --csv cortes_prio_1611.csv --label K-tail19-nb-r2; wait
```

## C21 — Cortes, rodada 2 — tail K=28 (1..28 na T1000, 29..40 na RTX 4050)
- [ ] feito

**luigi, root** (primeiro):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client
./target/release/client 873000 6 input_image2.bin 200.18.102.33:8050 --warmup 20 --reps 2400 --csv cortes_1611.csv --label K-tail28-nb-r2 --listen 0.0.0.0:9000
```
**peach T4, root** (logo em seguida, em até ~2 s):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
/root/venv_ort/bin/python3 tmig_ctl.py --trigger nvml --poll-ms 10 --prestage --mode partial --k 28 --dir tail --model 6 --a 200.18.102.33:18080 --b 200.18.102.19:18080 --sys 200.18.102.33:9999,200.18.102.19:9999 --log cortes_ctl_1611.csv --label K-tail28-nb-r2 & sleep 30; /root/venv_ort/bin/python3 prio_app.py --seconds 60 --n 1024 --window 0.25 --csv cortes_prio_1611.csv --label K-tail28-nb-r2; wait
```

## C22 — Cortes, rodada 2 — head K=10 (1..10 na RTX 4050, 11..40 na T1000)
- [ ] feito

**luigi, root** (primeiro):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client
./target/release/client 876000 6 input_image2.bin 200.18.102.33:8050 --warmup 20 --reps 2400 --csv cortes_1611.csv --label K-head10-nb-r2 --listen 0.0.0.0:9000
```
**peach T4, root** (logo em seguida, em até ~2 s):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
/root/venv_ort/bin/python3 tmig_ctl.py --trigger nvml --poll-ms 10 --prestage --mode partial --k 10 --dir head --model 6 --a 200.18.102.33:18080 --b 200.18.102.19:18080 --sys 200.18.102.33:9999,200.18.102.19:9999 --log cortes_ctl_1611.csv --label K-head10-nb-r2 & sleep 30; /root/venv_ort/bin/python3 prio_app.py --seconds 60 --n 1024 --window 0.25 --csv cortes_prio_1611.csv --label K-head10-nb-r2; wait
```

## C23 — Cortes, rodada 2 — head K=28 (1..28 na RTX 4050, 29..40 na T1000)
- [ ] feito

**luigi, root** (primeiro):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client
./target/release/client 879000 6 input_image2.bin 200.18.102.33:8050 --warmup 20 --reps 2400 --csv cortes_1611.csv --label K-head28-nb-r2 --listen 0.0.0.0:9000
```
**peach T4, root** (logo em seguida, em até ~2 s):
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/sys_test
/root/venv_ort/bin/python3 tmig_ctl.py --trigger nvml --poll-ms 10 --prestage --mode partial --k 28 --dir head --model 6 --a 200.18.102.33:18080 --b 200.18.102.19:18080 --sys 200.18.102.33:9999,200.18.102.19:9999 --log cortes_ctl_1611.csv --label K-head28-nb-r2 & sleep 30; /root/venv_ort/bin/python3 prio_app.py --seconds 60 --n 1024 --window 0.25 --csv cortes_prio_1611.csv --label K-head28-nb-r2; wait
```

## C24 — Fim — notebook
- [ ] feito

Ctrl+C no **notebook N-1**. Depois, **notebook N-2, root:**
```
hostname
pkill -f "release/runtime"; pkill -f "target/release/sys"
nvidia-smi -rgc; nvidia-smi -rmc
echo powersave | tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
```

## C25 — Fim — peach, luigi e coleta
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
tar czf /tmp/cortes_peach.tgz cortes_ctl_1611.csv cortes_prio_1611.csv; chmod 644 /tmp/cortes_peach.tgz; tar tzf /tmp/cortes_peach.tgz
```
**luigi, root:**
```
hostname
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client
tar czf /tmp/cortes_luigi.tgz cortes_1611.csv; chmod 644 /tmp/cortes_luigi.tgz; ls -la /tmp/cortes_luigi.tgz
```
**notebook, como guimvmatos** (cada pacote na sua subpasta):
```
hostname
mkdir -p /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client/tmig_1611/cortes_peach /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client/tmig_1611/cortes_luigi
cd /home/guimvmatos/Documents/wasmorchestrator/resnet/components/client/tmig_1611
scp superpeach:/tmp/cortes_peach.tgz .
scp superluigi:/tmp/cortes_luigi.tgz .
tar xzf cortes_peach.tgz -C cortes_peach
tar xzf cortes_luigi.tgz -C cortes_luigi
ls -la cortes_peach cortes_luigi
```
