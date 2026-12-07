# Ambiente dos testes

Detalhes completos (tabela de rede, hardware, software, onde roda cada componente, condições de cada teste) em `SETUP_E_PROTOCOLO.md` (escrito em 23/11 para a seção de setup do paper).

## Sites

| Site | Máquinas | Papel |
|---|---|---|
| Site 1 (UFSCar Sorocaba) | **peach** (Server 1: i9, T1000, iGPU Intel), **notebook** (Server 2: RTX 4050), **mario** (CPU Node 1: Xeon D, sem GPU), **luigi** (Client 1) | Tests 1–2 (parte), 4 e 5 |
| Site 2 (Unicamp, INTRIG) | **intrig** (Server 3: 2× Xeon 6526Y + L40S; BlueField-3 com 16× Cortex-A78AE), **jambu** (Client 2: EPYC 7313) | Tests 1–3 |

Sem rede entre os sites. Site 2: intrig↔jambu 941 Mbit/s, RTT 0,24 ms; intrig↔BF3 6,3–22,5 Gbit/s, RTT 0,19 ms. Site 1: rede de 1 GbE do laboratório (vazão de aplicação ~955 Mbit/s; RTT não medido diretamente).

## Condições comuns

- Clocks travados antes de medir: governor `performance`; T1000 `nvidia-smi -lgc 2100,2100`; RTX 4050 `-lgc 3105 -lmc 8001`; L40S `-lgc 2520 -lmc 9001`. No peach, o sys fixado nos núcleos P (`taskset -c 0,2,4,6,12,14`) e os contêineres Docker parados.
- Cliente em malha fechada (manda a próxima requisição só depois da resposta).
- Runtime: wasi-gfx-runtime 0.3.0 (Wasmtime 48.0.2, wgpu 29.0.0, Vulkan). Operadores de CPU em C (`-O3 -msimd128`), de GPU em Rust + WGSL via `wasi:webgpu`.
- Modelos: 1 R50, 2 VGG16-BN, 3 YOLO26n, 4 R18, 5 R34, 6 R18F, 7 R34F, 8 R50F, 9 VGGF (F = Conv+BN(+ReLU) fundidos na exportação). Entradas: `input_image2.bin` (224×224), `input_image.bin` (640×640, YOLO). Top-1 esperado: R18 530; R34/R50 489; VGG 904.
- Referência de corretude: ONNX Runtime CPU EP (1.23.2 no intrig; versões diferentes nas outras máquinas — ver `SETUP_E_PROTOCOLO.md`).
