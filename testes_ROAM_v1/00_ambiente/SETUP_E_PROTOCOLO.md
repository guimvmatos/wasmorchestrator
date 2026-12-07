# Experimental Setup, protocolo dos testes e o que os dados existentes já respondem

Tudo aqui foi conferido nos roteiros, logs e CSVs, ou vem de medição registrada. Onde falta informação, a linha diz **"a coletar"** e o bloco de comandos para obtê-la está no fim. Nada foi estimado.

---

## 1. Rede (tabela para o paper)

| Site | Path (nodes) | Used in | Link type | Nominal capacity | Measured | Topology | RTT (measured) |
|---|---|---|---|---|---|---|---|
| Site 1 | Server 1 ↔ CPU node (peach ↔ mario) | X1, X3 | Ethernet, campus LAN, same /24 (200.18.102.0/24) | 1 GbE | ~940 Mbit/s implied by bytes/time in earlier runs (no iperf3) | **a coletar** (same switch?) | **a coletar** (ping) |
| Site 1 | Client 1 ↔ Server 1 (luigi ↔ peach) | Test 4, X1, X3 | Ethernet, same /24 | 1 GbE (**a confirmar**, ethtool) | — | **a coletar** | **a coletar** |
| Site 1 | Server 1 ↔ Server 2 (peach ↔ notebook, wired `enp5s0`, 200.18.102.19) | Test 4 (B, E–J) | Ethernet, same /24 | **a coletar** (ethtool) | — | **a coletar** | **a coletar** |
| Site 2 | Server 3 ↔ Client 2 (intrig ↔ jambu) | Test 3 | Ethernet, same /24 (10.1.1.0/24); Broadcom bnxt_en on jambu | 1 GbE | iperf3: 941 Mbit/s both directions | same subnet, switch **a confirmar** | 0.24 ms (ping 0.29–0.45 ms in another measurement) |
| Site 2 | Server 3 host ↔ BlueField-3 Arm cores (intrig ↔ BF3) | Test 3 | Host PF `ens1f0np0` (10.200.0.1/30) ↔ BF3 `ovs-br0` (10.200.0.2/30): PCIe to the DPU, through the DPU's embedded switch (OVS), in DPU mode | not a cable; internal host–DPU path | iperf3: 6.30 Gbit/s (host→BF3), 22.5 Gbit/s (BF3→host) | internal to Server 3 | 0.19 ms |
| Site 2 | Client 2 ↔ BlueField-3 | — | no route | — | — | — | — |

**Notas que devem entrar no texto:**
- **Os dois sites são independentes.** Não há rede entre UFSCar e Unicamp, e nenhuma execução atravessa os dois.
- **BlueField-3:**
  - O caminho de dados é host ↔ DPU, interno ao Server 3. O rshim (`tmfifo_net0`, 192.168.100.x) foi usado só para gerência, nunca para dados.
  - O jambu não alcança a BF3. Por isso, em toda configuração com a BF3, ela troca tensores apenas com o intrig. As configurações "jambu → L40S → BF3" passam pelo intrig.
- **"1000 gbs" e "~1 ms de RTT" não batem com o que medimos:**
  - capacidade: os enlaces são de 1 GbE (941 Mbit/s no iperf3);
  - RTT entre os nós da Unicamp: 0,19–0,45 ms;
  - na UFSCar o RTT não foi medido com ping, e é preciso medir antes de declarar.
- **Tamanhos dos tensores (R18F):** saída do passo 10 = 802 KB, passo 19 = 401 KB, passo 28 = 200 KB, entrada = 602 KB. Ficam junto da descrição dos cortes, não no parágrafo de rede.
- **netem (X1 e X3):** `tc prio` + `netem` na saída, com filtro pelo IP do outro servidor. Afeta só peach ↔ mario. RTT somado dos dois lados (D/2 em cada nó); banda via `netem rate` nos dois sentidos.

---

## 2. Experimental Setup

### 2.1 Hardware e software

| Node | Site | CPU | GPU / DPU | OS / kernel | GPU driver | Role |
|---|---|---|---|---|---|---|
| Server 1 (peach) | 1 | Intel Core i9, **exact model a coletar** (Raptor Lake-S, pelo iGPU) | NVIDIA T1000 (Turing); Intel UHD Graphics 770 (PCI 8086:A780, Raptor Lake-S, Mesa) | Ubuntu 24.04 / **a coletar** | NVIDIA 580.196.07; Mesa **a coletar** | shared GPU, local CPU, iGPU, handler, controller, priority app |
| Server 2 (notebook) | 1 | Intel Core 5 210H | NVIDIA RTX 4050 Laptop (Ada) | Ubuntu **a coletar** | **a coletar** | remote GPU |
| CPU node (mario) | 1 | Intel Xeon D, **exact model a coletar** | — | Ubuntu 20.04, kernel lowlatency | — | CPU destination in X1/X3 (**falta na tabela do paper**) |
| Client 1 (luigi) | 1 | Intel Xeon D-1518 | (GPU sem driver funcional) | Ubuntu 20.04 | — | client |
| Server 3 (intrig) | 2 | 2× Intel Xeon Gold 6526Y (AVX-512), 256 GB | NVIDIA L40S (Ada); BlueField-3 (16× Arm Cortex-A78AE, Ubuntu 22.04 aarch64, DPU mode) | Ubuntu 22.04 / **a coletar** | **a coletar** | GPU, Xeon, Arm targets |
| Client 2 (jambu) | 2 | AMD EPYC 7313 (16c/32t, AVX2, sem AVX-512), 62 GB | — | Ubuntu 20.04.6 / 5.4 | — | client and CPU target |

**Software comum (parágrafo curto, fora da tabela):**

| Item | Versão |
|---|---|
| Host runtime | wasi-gfx-runtime 0.3.0 |
| Wasmtime | 48.0.2 |
| WebGPU (`wasi:webgpu` 0.3.0-rc.2 sobre wgpu-core) | 29.0.0, backend Vulkan |
| Toolchain | Rust 1.97.1 (notebook) / 1.99.1 (servidores); wasi-sdk 25; wit-bindgen-cli 0.60/0.63; wac 0.10.1/0.12.0; wkg 0.15.1/0.16.1 |
| Alvo | `wasm32-wasip2` |
| Referência | ONNX Runtime (CPU EP) |

- Wasmtime e wgpu: versões do Cargo.lock do notebook. O Cargo.toml fixa as séries 48 e 29; o lock é gerado em cada máquina, então o patch pode variar, a conferir se for declarar exato.
- **Commits por teste:**
  - X1: `eb46edc`;
  - Tests 1–3 e X3: `1809642`;
  - Test 4: `1809642` + correção do laço do sys (porta de controle a cada 1 ms) + `tmig_ctl.py`/`prio_app.py` (hash do commit de 16/11: **a coletar** com `git log`).
- ⚠️ **ONNX Runtime não tem uma versão só:** 1.23.2 no intrig, 1.31.1 no venv do peach, versão antiga no jambu (Python 3.8). O paper diz "1.23.2" para tudo. Ou se declara a faixa, ou se diz "1.23.2 on Site 2, 1.31.1 on Site 1".

**Fixação de clock (todas as medições):**

| Recurso | Configuração |
|---|---|
| Governor de CPU | `performance` em todo nó medido |
| T1000 | `nvidia-smi -lgc 2100,2100` (`-lmc` não suportado; sob carga cai a ~1605–1875 MHz por limite de potência) |
| RTX 4050 | `-lgc 3105 -lmc 8001` |
| L40S | `-lgc 2520 -lmc 9001` |
| peach | sys fixado nos núcleos P (`taskset -c 0,2,4,6,12,14`); contêineres Docker parados durante os testes |
| intrig | sys fixado no NUMA 1 |

### 2.2 Onde cada componente roda

| Test | Client | Handler | Controller | Groups | Priority app |
|---|---|---|---|---|---|
| Test 1–2 (portability/correctness) | local to each target | same node | — | 1 group with the full catalog (24 operators), managed by the local sys | — |
| Test 3 (live split, Site 2) | **jambu** (also hosts a group) | intrig | `cut_ctl.py` on intrig | intrig: L40S group (sys); jambu: CPU group (sys); BF3: CPU group (sys) | — |
| Test 4 (GPU contention, Site 1) | **luigi** | peach | `tmig_ctl.py` on **peach** | peach: T1000 group (sys, port 18080); **iGPU group (runtime started by hand, port 18090, outside sys)**; **local CPU group (runtime started by hand, `WASMORCH_NO_GPU=1`, port 18095, outside sys)**; notebook: RTX 4050 group (sys) | **peach**, T1000 |
| X1 | luigi | peach | — (fixed placement) | peach + mario, CPU only, type-based placement | — |
| X3 | luigi | peach | `cut_ctl.py` on peach | peach: T1000 group; mario: CPU group | — |

- **No Test 4, quatro coisas dividem o Server 1 com o app prioritário:** o handler, o controlador, o sys e os runtimes. Declarar isso ajuda a interpretar o teto de 91–95% sem afirmar causa.
- **Os destinos locais do Test 4 (iGPU e CPU) foram subidos à mão, fora do sys,** e portanto sem a caixa de entrada. O destino remoto (notebook) estava atrás do sys, com caixa de entrada. Declarar.

### 2.3 Condições comuns das medições

| Item | Test 1–2 | Test 3 | Test 4 | X1 | X3 |
|---|---|---|---|---|---|
| Regime do cliente | 1 cliente, malha fechada | 1 cliente, malha fechada (MM: 3 clientes, 1 por modelo) | 1 cliente, malha fechada | 1 cliente, malha fechada | 1 cliente, malha fechada |
| Aquecimento descartado | 10 requisições (1ª fria registrada à parte) | 0 (série contínua; a 1ª requisição entra) | 20 requisições do cliente; o app faz 1 multiplicação de aquecimento antes de medir | 0–10 (**a conferir no roteiro**) | 0 |
| Execuções independentes | 1 por modelo × dispositivo | 1 por cenário (cada uma com 15 trocas; D1 5 trocas; D2 8) | **2 rodadas por configuração** | 1 por condição | 1 por condição |
| Requisições | 50–200 (CPU lenta: 2–5) | 5000 (C1, C2), 15000 (D1), 732 (D2, interrompido), 5000/3000/1500 (MM) | 1400–3000 por rodada | 30–50 por condição | 2000 por condição |
| Estatística reportada | mediana | mediana por configuração | média na janela (+ mediana, p99 no CSV) | mediana, p95, p99 | mediana por configuração |
| Grupos/pesos no início | catálogo completo montado; pesos em cache após a 1ª | catálogo completo nos nós, **exceto D1** (jambu e BF3 sem os kernels do R18F → montados sob demanda) | todos os destinos já no ar; preparo só valida | grupos fixos | catálogo completo nos dois nós (`built` vazio) |
| Relógios entre máquinas | — | cliente e controlador em máquinas diferentes (sem NTP alinhado) | luigi ~23,2 s atrás do peach; alinhado pelo degrau de latência no commit | — | luigi ~24–25 s atrás; alinhado pelo encaixe das trocas |

---

## 3. Protocolo de cada teste (para a nova subseção)

### Test 1–2 — Portabilidade e corretude
- **Combinações verificadas de fato:**

  | Binário | md5 | Alvos | Modelos verificados |
  |---|---|---|---|
  | GPU (24 operadores, montado no intrig) | `03cedf7a…` | L40S, RTX 4050, T1000, iGPU Intel | R18F + YOLO26n em todos (iGPU YOLO: 1 requisição) |
  | CPU (24 operadores, 2,4 MB, montado no EPYC) | `1882f0f4…` | EPYC, Xeon 6526Y, BF3 Arm | R18F (PASS nos três) |

  Fora do "mesmo binário", com grupo montado localmente:
  - L40S PASS nos 9 modelos;
  - T1000 e RTX 4050 PASS nos 9;
  - EPYC: R18F, YOLO, R34F, R50F, VGGF;
  - BF3: R18F e VGGF (R34F/R50F só top-1).
- **Entradas:** **1 imagem** por família (224×224 para classificadores; 640×640 para o YOLO).
- **Critério:** erro absoluto máximo no tensor de saída inteiro contra o ONNX Runtime CPU EP. Tolerância 1e-3 (classificadores) e 1e-2 (YOLO).
  - A checagem completa roda sobre **uma** resposta (`output_received.bin`).
  - Nas séries longas, a checagem por requisição é só o top-1 (classe 530), e não existe para o YOLO.

### Test 3 — Corte ao vivo (Site 2)

⚠️ **O texto atual tem quatro divergências com o que rodou:**

1. **Intervalo entre trocas:** o paper diz 15 s. Na verdade foram **5 s** (C1, C2, MM, D1) e **12 s** (D2, YOLO).
2. **Cenário (c):** diz que o corte 10,28 L40S → EPYC → L40S "cria os grupos sob demanda". **Não criou**: em C1 o `built` está vazio. A composição sob demanda aconteceu no D1, no corte 19 (L40S 1–19 → EPYC), com 3,1 s de montagem no jambu.
3. **Cenário (f):** diz que o R18F roda "EPYC → L40S → BF3". No MM, o R18F percorreu **o roteiro inteiro do C2** (15 trocas e 7 configurações, incluindo esta), com R50F e YOLO fixos na L40S.
4. **Cenário (a):** chamado de "within-host". A BF3 está no Server 3, mas o tensor cruza o caminho PCIe/OVS host ↔ DPU por TCP. Melhor "same server, host-to-DPU path".

| Cenário do paper | Execução real | Trocas | Requisições | Verificação feita |
|---|---|---|---|---|
| (a) YOLO L40S 1–17 → BF3 | D2, uma das configurações | 8 no roteiro D2 (12 s) | 732 no D2 inteiro (interrompido) | sem top-1; PASS só na saída final (D2b, tudo na GPU) |
| (b) YOLO L40S 1–17 → EPYC | D2 | idem | idem | idem |
| (c) R18F L40S → EPYC → L40S @10,28 | C1, sem montagem | 15 (5 s) | 5000 | top-1 em todas (5000/5000); 15 em voo, todas corretas |
| (c') composição sob demanda | D1: L40S 1–19 → EPYC (montou [6,7,8,23,24] em 3,1 s) | 5 | 15000 (D1 inteiro) | 15000/15000 top-1; 779 requisições durante os preparos longos |
| (d) YOLO BF3 → L40S → EPYC @4,28 | D2 | idem | idem | idem (a configuração inversa não teve requisição inteira na janela) |
| (e) R18F EPYC → L40S → BF3 @10,28, sob demanda | D1, 2ª troca (BF3 montou em 6,5 s) | — | (no D1) | idem D1 |
| (f) multimodelo | MM: R18F com o roteiro do C2 + R50F e YOLO fixos na L40S | 15 | 5000 R18F, 3000 R50F, 1500 YOLO | top-1 R18F e R50F 100%; YOLO sem erro de execução (sem top-1) |

- **Caminho por requisição:** os logs dos grupos (`receiver_logs`) **não foram coletados** na Unicamp. A partir dos dados existentes, não dá para auditar o caminho de cada requisição.

### Test 4 — Contenção de GPU

**Carga prioritária.** Processo Python independente (wgpu-py/Vulkan) que multiplica matrizes 1024×1024 FP32 num shader WGSL:
- 4 multiplicações por envio, esperando a GPU terminar (`read_buffer`);
- vazão registrada em janelas de 0,25 s;
- 60 s de duração.

Justificativa: é uma carga de GPU contínua, limitada por cômputo, sem relação com o nosso sistema e com vazão fácil de medir.

**Cronologia de cada rodada:**
1. cliente começa (inferência inteira na T1000);
2. ~2 s depois, o controlador sobe;
3. 30 s depois, o app começa;
4. detecção e troca;
5. o app termina após 60 s;
6. detecção da saída e volta à T1000;
7. o cliente termina sozinho.

**Detecção, duas versões:**

| | v1 (A, B, D, H, L) | v2 (C, E, F, G, I, J, K) |
|---|---|---|
| Como detecta | Lê a tabela de processos do `nvidia-smi` | Biblioteca NVML |
| Intervalo | Intervalo de 50 ms + o tempo da própria chamada | 10 ms |
| Preparo | Na hora da detecção | Configuração de destino preparada na partida (`--prestage`) |
| Porta de controle do sys | Consultada a cada 50 ms | Consultada a cada 1 ms |

- **Regra:** a GPU conta como tomada quando há nela um processo que não é runtime do ROAM nem servidor gráfico.

**Marcos (definições precisas):**

| Marco | Definição | Onde é registrado |
|---|---|---|
| `t_proc_start` | o processo do app começou (antes dos imports) | app (relógio do peach) |
| `t_signal` (detecção) | primeira consulta em que o controlador vê o processo na GPU | controlador |
| `t_prepared` | todos os sys responderam ao preparo (v2: igual a `t_signal`, já estava preparado) | controlador |
| `t_committed` | todos os sys confirmaram a gravação da nova versão | controlador |
| `t_device` | o app terminou de criar o device da GPU (só v2) | app |
| `t_gpu_ready` | o app terminou o aquecimento e começou a medir | app |

**Janelas de medição.**
- O texto atual usa "detecção + 2 s" para a latência e "commit + 2 s" para a vazão.
- **Recalculei as duas com a mesma janela:** a diferença máxima é 0,01 ms na latência média e 0,09 GFLOP/s na vazão, porque detecção e commit distam 1–98 ms.
- **Sugestão:** unificar como "de 2 s após o commit até a saída do app" e dizer em uma frase que a escolha não altera os números.

**Referências estáticas** (cada destino sozinho, sem app):

| Referência | Valor |
|---|---|
| T1000 | 49,4 ms |
| CPU local | 1365 ms |
| RTX 4050 | 35,3 ms |
| iGPU | 278,4 ms |
| App sozinho por 60 s | 211,5 GFLOP/s |

---

## 4. O que os dados existentes já respondem (calculado agora, sem teste novo)

### 4.1 Transição: cauda da latência na troca e na volta (Test 4, 24 rodadas)

Arquivo: `tmig_dados/tmig_transition.csv`.

- **Requisições em voo no commit:** exatamente 1 por troca (malha fechada). A latência dela ficou dentro da faixa do posicionamento antigo ou do novo em todas as 24 rodadas. Nenhuma passou do maior valor do regime estável da própria rodada.
- **Primeiros 2 s após a detecção:** a mediana já é a do regime novo. Exemplos:
  - B: 36,1 ms nos primeiros 2 s contra 36,2 ms estável;
  - G: 72,1 contra 75,9;
  - C: 277,6 contra 278,1.

  Um único pico na E r1 (190,7 ms, contra o máximo de 80,7 no regime estável).
- **Volta à T1000:** a mediana nos 2 s após a volta fica em 51–55 ms, contra 50–51 ms antes da troca. O máximo é 86 ms.
- **Picos isolados no regime estável** dos destinos remotos: 1 requisição de 240–288 ms em B r1, F r1, H r1 e J r1. Ocorrem no meio da janela, não na troca; causa não investigada.

### 4.2 Dispersão (Test 4)

Arquivo: `tmig_dados/tmig_dispersion.csv`.

- Desvio padrão por rodada:
  - inferência: 0,6–9 ms nos destinos de GPU, 6–35 ms nos de CPU;
  - vazão do app: 3–12 GFLOP/s, entre ~200 janelas de 0,25 s por rodada.
- Rodadas r1 × r2 por configuração:
  - latência média ±1,5 ms nas GPUs, até ±21 ms na CPU (L);
  - vazão ±3 GFLOP/s, exceto C (204,5 contra 197,3).
- **Limite:** são 2 rodadas por configuração. O desvio entre janelas não substitui repetições independentes. Um intervalo de confiança honesto exige mais rodadas.

### 4.3 Comparação com posicionamento estático no destino (Test 4)

| Config | Latência estável após mover | Destino sozinho (estático) | Diferença |
|---|---|---|---|
| B → RTX 4050 | 36,2 ms | 35,3 ms | +2,5% |
| C → iGPU | 278,0 ms | 278,4 ms | ≈0 |
| D → CPU local | 1441–1456 ms | 1365 ms | +6% (a CPU do peach é dividida com o processo do app e o controlador) |

**Leitura:** depois da troca, a inferência roda como rodaria se tivesse começado lá.

### 4.4 Rede (X1 e X3)

Já calculado e com figuras em `netem_dados/figs/`.

### 4.5 O que **não** dá para responder sem medição nova

| Pedido | Por quê | O que precisaria |
|---|---|---|
| Auditoria do caminho por requisição | `receiver_logs` não foram coletados no Test 3 nem no Test 4 | Repetir com os logs dos grupos guardados (versão + passos por requisição) |
| Mais repetições independentes | 2 rodadas por configuração | ≥5 rodadas nas configurações principais (A, B, C, D e um corte) |
| Decomposição de custo (cômputo × runtime × cópias × rede) | não há marcas de tempo por etapa nos dados novos | instrumentação por passo no receiver (os campos existem no log; faltou coletar) |
| Corretude com várias entradas | 1 imagem | N imagens com referência do ORT, saída salva por requisição |
| Outras redes e maior concorrência | só UFSCar, 1 cliente | netem na Site 2; multicliente sob troca |
| Ablação do slow start | não feita | `tcp_slow_start_after_idle=0` no X3 |

---

## 5. Comandos para coletar o que falta

**superpeach (root):**
```
hostname
lscpu | grep -E "Model name|Socket|Core|Thread"; uname -r; grep PRETTY /etc/os-release
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
vulkaninfo --summary 2>/dev/null | grep -E "deviceName|driverInfo|driverVersion"
IF=$(ip -o route get 200.18.102.27 | awk '{for(i=1;i<=NF;i++) if($i=="dev"){print $(i+1)}}'); echo $IF; ethtool $IF | grep -E "Speed|Duplex"
ping -c 100 -i 0.2 -q 200.18.102.27; ping -c 100 -i 0.2 -q 200.18.102.25; ping -c 100 -i 0.2 -q 200.18.102.19
traceroute -n 200.18.102.27 2>/dev/null | head -3
```

**supermario (root):**
```
hostname
lscpu | grep -E "Model name|Socket|Core|Thread"; uname -r; grep PRETTY /etc/os-release
IF=$(ip -o route get 200.18.102.33 | awk '{for(i=1;i<=NF;i++) if($i=="dev"){print $(i+1)}}'); echo $IF; ethtool $IF | grep -E "Speed|Duplex"
```

**superluigi (root):**
```
hostname
lscpu | grep -E "Model name"; uname -r; grep PRETTY /etc/os-release
IF=$(ip -o route get 200.18.102.33 | awk '{for(i=1;i<=NF;i++) if($i=="dev"){print $(i+1)}}'); echo $IF; ethtool $IF | grep -E "Speed|Duplex"
```

**notebook (root):**
```
hostname
lscpu | grep -E "Model name"; uname -r; grep PRETTY /etc/os-release
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
ethtool enp5s0 | grep -E "Speed|Duplex"
cd /home/guimvmatos/Documents/wasmorchestrator && sudo -u guimvmatos git log --oneline -8
```

**intrig (root), se ainda houver acesso:**
```
hostname
uname -r; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
ethtool ens1f0np0 | grep -E "Speed|Duplex"
```

**Topologia:** se os nós passam pelo mesmo switch, quem responde é o administrador da rede ou o `traceroute` (1 salto = mesma LAN). Se não houver como confirmar, escreva "same campus LAN subnet" sem afirmar o switch.
