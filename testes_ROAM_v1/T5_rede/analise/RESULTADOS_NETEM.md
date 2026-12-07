# Testes com netem — versão atual (caixa de entrada + caixa de saída persistente)

Só entram aqui as duas baterias rodadas com o transporte atual: caixa de entrada (relay) no sys, caixa de saída com conexão TCP persistente por destino e `TCP_QUICKACK`. As baterias antigas (E5 de 04/11, F5/F5b de 07/11) usavam conexão nova a cada salto e **não devem entrar no paper**.

| Teste | Data | Local | O que mede |
|---|---|---|---|
| **X1** — custo por salto | 11/11 | UFSCar: peach + mario, cliente no luigi | Quantos RTTs cada salto entre nós paga, com a caixa de saída ligada × desligada, e o termo bytes/banda |
| **X3** — corte ao vivo sob rede degradada | 14/11 | UFSCar: peach (T1000) + mario (CPU), cliente no luigi | Trocas de corte ao vivo sob 4 condições de rede; corretude, latência por configuração e validação do modelo de custo |

Os dados brutos e o script que recalcula tudo estão em `netem_dados/` (`raw/`, `analyze_netem.py`, `x1_summary.csv`, `x3_summary.csv`, `x3_controller.csv`, `x3_cost_model.csv`).

---

## Como a rede foi degradada (vale para os dois)

- Script `resnet/sys_test/fase3_netem.sh`: `tc` com `prio` e `netem` na interface de saída, com filtro `u32` que casa **só o IP do outro servidor**.
  - O tráfego cliente ↔ handler, o SSH e o resto não são afetados.
- **RTT:** `set <ip do outro> D/2` rodado **nos dois** servidores, somando D ms ao RTT peach ↔ mario.
- **Banda:** `netem rate` (100 ou 10 Mbit/s) nos dois sentidos, com atraso 0.
- **Enlace sem netem:** 1 GbE entre peach e mario.
- `clear` entre condições, conferido com `tc qdisc show`.

**Máquinas** (o mario não está na tabela de hardware do paper; o modelo exato do processador precisa ser conferido, os registros dizem só "Xeon D"):

| Nome no lab | No paper | Papel |
|---|---|---|
| superpeach | Server 1 | T1000 (clock travado `-lgc 2100`), CPU i9; handler e grupo de entrada |
| supermario | (não listado) | nó só CPU (`--no-gpu`) |
| superluigi | Client 1 | cliente em malha fechada |

---

## X1 — custo por salto (11/11)

### Montagem
- **Modelo:** ResNet-18 **não fundido** (model_id 4), entrada 224×224 FP32, batch 1.
- **Posicionamento por tipo de operador**, só CPU nos dois servidores:
  - grupo no peach com {Conv, BN, ReLU, MaxPool};
  - grupo no mario com {Add, GAP, Flatten, Gemm, Dropout}.
  - Isso dá **25 saltos peach ↔ mario por requisição** (conferido nos logs dos grupos) e **9,13 MB** cruzando a rede por inferência.
  - O posicionamento por tipo foi escolhido de propósito: muitos saltos com tensores pequenos e médios deixam o custo por salto mensurável.
- **Caixa de saída:** ligada (padrão) × desligada (arquivo `sys_test/outbox_off`, conexão nova a cada salto). A caixa de entrada (relay) estava ligada nos dois casos.
- **Condições:** base, +1, +5, +10, +25 ms de RTT e 100 Mbit/s com a caixa ligada; base, +10, +25 ms com a caixa desligada.
- **Repetições:** 30–50 requisições por condição, sem trocas. Cliente no luigi.
- **Versão do código:** commit `eb46edc`, antes do mecanismo de corte versionado (não há trocas neste teste).

### Resultados (ms)

| Caixa de saída | Condição | n | Mediana | Média | p95 | p99 |
|---|---|---|---|---|---|---|
| ligada | base | 50 | 1618,8 | 1619,1 | 1621,6 | 1635,5 |
| ligada | +1 ms RTT | 50 | 1641,5 | 1641,9 | 1644,4 | 1662,5 |
| ligada | +5 ms RTT | 50 | 1789,2 | 1789,5 | 1794,9 | 1796,6 |
| ligada | +10 ms RTT | 30 | 2005,1 | 2006,9 | 2013,5 | 2015,0 |
| ligada | +25 ms RTT | 30 | 2679,9 | 2680,5 | 2685,8 | 2695,5 |
| ligada | 100 Mbit/s | 30 | 2327,6 | 2327,5 | 2338,6 | 2344,3 |
| desligada | base (`off-base2`) | 30 | 1632,2 | 1631,6 | 1637,3 | 1637,4 |
| desligada | +10 ms RTT | 30 | 3643,3 | 3684,7 | 3966,6 | 4089,7 |
| desligada | +25 ms RTT | 30 | 6137,4 | 6166,9 | 6437,5 | 6484,0 |

- **Corretude:** top-1 = 530 em todas as 360 requisições.
- **Rodada descartada:** `off-base` (2329 ms), porque o netem de 100 Mbit/s ficou aplicado. Foi refeita como `off-base2`.

### Derivados

| Grandeza | Caixa de saída ligada | Desligada |
|---|---|---|
| Inclinação latência × RTT adicionado | **42,9 ms por ms** (R² 0,998; 5 pontos) | **179,1 ms por ms** (R² 0,997; 3 pontos) |
| k = inclinação ÷ 25 saltos | **1,72 RTT por salto** | **7,16 RTT por salto** |
| Diferença na base | — | caixa ligada é 13 ms mais rápida (~0,5 ms por salto) |

- **Leitura:** com conexão persistente, cada salto paga ~1,7 RTT em vez de ~7. O ganho praticamente não aparece em LAN (13 ms em 25 saltos) e cresce linearmente com o RTT: a +25 ms, 2,68 s contra 6,14 s.
- **Banda (100 Mbit/s):** +708,8 ms medidos sobre a base.
  - Previsto bytes × (1/100 Mbit/s − 1/1 Gbit/s) = **+657,4 ms → erro +7,8%**.
  - **Correção em relação ao que eu tinha registrado:** antes anotei "−2,9%", comparando com 9,13 MB ÷ 100 Mbit/s = 730 ms, sem descontar o tempo de transmissão a 1 GbE que já está na base. O certo é +7,8%, o mesmo método do teste de 07/11.

---

## X3 — corte ao vivo sob rede degradada (14/11)

### Montagem
- **Modelo:** ResNet-18 **fundido** (R18F, model_id 6, 40 passos), entrada 224×224 FP32, batch 1.
- **Nós:** peach com o grupo de GPU na T1000 + handler; mario com o grupo de CPU.
  - Catálogo completo nos dois: nenhum grupo precisou ser montado durante as trocas (`built` vazio em todas).
- **Posicionamento por faixa de passos** (o mecanismo do paper), trocado ao vivo pelo `cut_ctl.py`:
  - duas fases (prepara em todos, grava em todos);
  - versão do corte carimbada pelo handler em cada requisição.
- **Roteiro:** 15 trocas, uma a cada 12 s, com sete configurações percorridas duas vezes (voltando a "tudo na T1000" no meio e no fim):

| Configuração | Tensores que cruzam peach ↔ mario |
|---|---|
| tudo na T1000 | nenhum |
| T1000 1–28, mario 29–40 | 200 KB (saída do passo 28) |
| T1000 1–19, mario 20–40 | 401 KB |
| T1000 1–10, mario 11–40 | 802 KB |
| mario 1–19, T1000 20–40 | entrada 602 KB + 401 KB |
| T1000 1–10, mario 11–28, T1000 29–40 | 802 KB + 200 KB |
| mario 1–10, T1000 11–28, mario 29–40 | 602 + 802 + 200 KB |

- **Condições de rede:** base (1 GbE), +10 ms de RTT, 100 Mbit/s, 10 Mbit/s. Uma rodada do roteiro por condição.
- **Carga:** 2000 requisições por condição, cliente em malha fechada no luigi.
- **Versão do código:** commit `1809642`, com o sys ainda consultando a porta de controle a cada 50 ms. Por isso a gravação leva ~51 ms aqui; a correção para 1–3 ms veio em 16/11.
- **Alinhamento de relógios:** o luigi estava ~24–25 s atrás do peach. O deslocamento foi estimado por condição, pelo encaixe dos degraus de latência nas trocas, com **0 requisições mal classificadas**. As requisições que estavam em voo durante uma troca foram contadas à parte.

### Corretude e trocas

| Condição | Requisições | top-1 errado | Trocas ok | Em voo numa troca (todas corretas) | Preparo mín/mediana/máx (ms) | Gravação mediana (ms) |
|---|---|---|---|---|---|---|
| base | 2000 | 0 | 15/15 | 15 | 12 / 44 / 54 | 51 |
| +10 ms RTT | 2000 | 0 | 15/15 | 15 | 32 / 58 / 67 | 51 |
| 100 Mbit/s | 2000 | 0 | 15/15 | 15 | 19 / 36 / 50 | 51 |
| 10 Mbit/s | 2000 | 0 | 15/15 | 15 | 19 / 40 / 358 | 51 |

**Total: 60/60 trocas, 8000/8000 requisições corretas, 60 requisições em voo durante uma troca, todas corretas.**

### Latência por configuração (mediana em ms; n = requisições inteiras dentro da janela da configuração, somando as duas passagens)

| Configuração | base | +10 ms RTT | 100 Mbit/s | 10 Mbit/s | n (base) |
|---|---|---|---|---|---|
| tudo na T1000 | 49,0 | 49,3 | 49,1 | 49,6 | 477 |
| T1000 1–28 + mario | 1195,9 | 1230,5 | 1207,8 | 1352,1 | 18 |
| T1000 1–19 + mario | 2395,9 | 2463,6 | 2426,6 | 2739,0 | 8 |
| T1000 1–10 + mario | 3622,9 | 3718,0 | 3680,1 | 4277,0 | 4 |
| mario 1–19 + T1000 | 2906,8 | 3008,5 | 2958,0 | 3710,7 | 6 |
| T1000 / mario / T1000 | 2479,2 | 2601,8 | 2565,9 | 3327,8 | 7 |
| mario / T1000 / mario | 2834,8 | 2981,6 | 2945,8 | 4138,5 | 8 |

- **"Tudo na T1000" não muda com a rede** (49,0–49,6 ms): nada cruza peach ↔ mario.
- **n pequeno nas configurações com o mario:** 4–18 requisições por configuração, porque o mario leva 1,2–3,6 s por requisição numa janela de 12 s. As medianas são estáveis (p95 a ~1–3% da mediana), mas os incrementos de 100 Mbit/s (12–115 ms) ficam na mesma ordem do ruído.

### Modelo de custo: Δ ≈ bytes × (1/banda − 1/1 Gbit/s) + travessias × k × RTT

| Configuração | Bytes cruzando | 100 Mbit/s: previsto / medido | 10 Mbit/s: previsto / medido (erro) | +10 ms RTT: Δ | RTTs por travessia |
|---|---|---|---|---|---|
| T1000 1–28 + mario | 201 KB | 14,5 / 11,9 | 159,0 / 156,2 (−1,7%) | +34,6 | 3,5 |
| T1000 1–19 + mario | 401 KB | 28,9 / 30,7 | 317,9 / 343,1 (+7,9%) | +67,7 | 6,8 |
| T1000 1–10 + mario | 803 KB | 57,8 / 57,2 | 635,8 / 654,1 (+2,9%) | +95,1 | 9,5 |
| mario 1–19 + T1000 | 1004 KB (2 travessias) | 72,3 / 51,2 | 794,8 / 803,9 (+1,1%) | +101,7 | 5,1 |
| T1000 / mario / T1000 | 1004 KB (2) | 72,3 / 86,7 | 794,8 / 848,6 (+6,8%) | +122,6 | 6,1 |
| mario / T1000 / mario | 1606 KB (3) | 115,6 / 111,0 | 1271,7 / 1303,7 (+2,5%) | +146,8 | 4,9 |

- **Banda:** a 10 Mbit/s, onde o termo é grande em relação ao ruído, o bytes/banda prevê o acréscimo com **erro de −1,7% a +7,9%** nas seis configurações. A 100 Mbit/s o termo previsto (12–116 ms) é comparável ao ruído com n = 4–18; não serve para validar.
- **RTT:** cada travessia pagou **3,5–9,5 RTTs**, crescendo com o tamanho do tensor (200 → 401 → 802 KB: 3,5 → 6,8 → 9,5). É bem mais que o k = 1,72 do X1.
  - **Hipótese, não confirmada:** slow start depois de ociosidade. No X3 a conexão peach ↔ mario fica parada 1–3 s entre requisições, enquanto o mario computa, e o Linux reinicia a janela de congestionamento (`tcp_slow_start_after_idle=1`). No X1 os 25 saltos são seguidos e a janela não esfria.
  - **A ablação com `tcp_slow_start_after_idle=0` não foi feita.**

---

## O que dizer no paper (sugestão)

- **Descrição do teste:** um "Test 5: Network cost of relocation" (ou uma extensão do Test 3), rodado na Site 1 com Server 1 + o nó CPU (mario) + Client 1:
  - **X1** caracteriza o custo por salto do transporte entre grupos;
  - **X3** mostra o corte ao vivo sob RTT e banda emulados.
- **Resultados em uma frase cada:**
  - X1: com conexões persistentes entre caixas, cada salto entre nós custa ~1,7 RTT, contra ~7 RTT com conexão nova por salto.
  - X3, corretude: 60 trocas ao vivo sob quatro condições de rede, 8000 requisições sem erro, incluindo as 60 em voo durante uma troca.
  - X3, modelo de custo: a 10 Mbit/s, bytes/banda prevê o acréscimo de latência com erro de até 8%.
  - X3, RTT: depois de ociosidade, cada travessia pagou 3,5–9,5 RTT, crescendo com o tamanho do tensor. É a limitação de rede a declarar, com a hipótese do slow start marcada como não confirmada.

**Ressalvas a declarar:**
- No X1, o posicionamento é por tipo de operador, não por faixa, e só CPU. Ele serve para caracterizar o transporte, não o mecanismo de corte.
- No X3, a gravação de ~51 ms reflete a versão do sys anterior à correção de 16/11.
- Um modelo (ResNet-18), um par de nós, 2000 requisições por condição. Corretude conferida pelo top-1 de uma única imagem de entrada.
- A tabela de hardware precisa incluir o mario.
