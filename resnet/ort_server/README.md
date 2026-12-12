# ort_server — ONNX Runtime no lugar do grupo ("Justo 2", 11/12)

Versão separada, sem tocar em handler, sys nem grupos. O servidor fica na porta do grupo
(18080) e fala o mesmo protocolo (recebe WOF2 do handler, devolve 1 byte de ack, responde ao
client com WOF2). Client e handler são os de sempre; o sys NÃO roda junto (mesma porta).

Caminho medido: client → handler → ORT (session.run) → client, todo por TCP, igual ao nosso.

- `ort_server.py --ep webgpu|cpu|cuda [--porta 18080] [--modelos 10,11,9,12] [--csv ort_server_req.csv]`
- Placa (WebGPU): `VK_ICD_FILENAMES=...` (e/ou `--vendor 4318`).
- Log por requisição: `req,model,bytes_in,t_conn,t_read,t_dec,t_run0,t_run1,t_end` (µs).
- Precisa de uma `routing_table.json` no sys_test que aponte para 127.0.0.1:18080
  (`python3 fase3_table.py init 1 1,...,26`).
- Teste de protocolo no container (11/12): ack ok, resposta WOF2 lida, saída correta.
- Sem o sys no ar, a parte `table` da `routing_table.json` fica vazia (quem a preenche é o sys).
  Preencher antes do handler (backup antes):
  `python3 -c "import json; p='routing_table.json'; d=json.load(open(p)); d['table']={str(k):'127.0.0.1:18080' for k in range(1,27)}; json.dump(d,open(p,'w'),indent=2)"`
- O binário do handler se chama `client`: derrubar pela porta (`fuser -k 8050/tcp`), não pelo nome.
