# Ficha de arquitetura: GridVision (G4), versão final

Cliente: Neoenergia Pernambuco. Integrantes: João Pedro Lins e Henrique Bouwman.
Os números vêm de [`projeto_final.ipynb`](projeto_final.ipynb), salvo quando outra fonte é citada. Estimativa e hipótese estão marcadas.

**O que mudou desde o Lab 02:** o detector e o leitor, que eram planos, foram treinados. As três redes agora usam a mesma partição por lote.

## 1. Decisão apoiada

- **Decisão:** a foto sustenta a leitura informada pelo leiturista? O sistema responde ou manda para **revisar**.
- **Unidade de análise:** uma foto. Uma leitura pode ter mais de uma.
- **Quem age:** o analista de fiscalização de leitura.
- **Erro mais caro:** confirmar uma leitura errada, porque o erro chega à fatura. Mandar uma foto boa para revisão custa menos.
- **Onde roda:** em lote, em CPU, fora dos sistemas do cliente.

## 2. Sub-tarefas

| Sub-tarefa | Aprendida ou regra? | Tipo | Saída | Ativação | Perda | Rótulo |
|---|---|---|---|---|---|---|
| Cena | Aprendida | Classificação exclusiva | 4 logits | softmax | entropia cruzada | 500 fotos |
| Defeitos | Aprendida | Multirrótulo | 5 logits | sigmoide | BCE com logits | 500 fotos |
| Localizar medidor, placa e visor | Aprendida | Detecção | caixas, classe e confiança | sigmoide por classe | caixa (CIoU + DFL) e BCE | 500 fotos, 1.229 caixas |
| Ler o visor | Aprendida | Sequência | 32 passos x 12 símbolos | softmax por passo | CTC | 356 transcrições e 862 pseudo-rótulos de treino |
| Comparar leitura lida e informada | **Regra** | Igualdade sem zeros à esquerda | confere ou diverge | | | |
| Responder ou revisar | **Regra** | Limiar sobre a confiança | 2 ou 3 estados | | | |

O número do medidor (placa) é localizado, mas não é lido pelas redes desta entrega. No app do GridVision, quem lê é o PP-OCR.

## 3. Pipeline

```
foto ──► [1] triagem (MobileNetV3) ──► nota baixa: REVISAR ou REPROVA
              │
              ▼
         [2] detector (YOLO11n) ──► sem visor: REVISAR
              │ recorte do visor, 8% de folga, resolução original
              ▼
         [3] leitor (CRNN + CTC) ──► confiança < limiar: REVISAR
              │
              ▼
         [4] comparação com o informado (regra) ──► CONFERE / DIVERGE
```

| Estágio | Taxa na validação | Amostra |
|---|---|---|
| 1. Cena certa | 0,816 | 125 fotos |
| 2. Visor localizado (IoU ≥ 0,5) | 0,978 | 135 fotos com visor |
| 3. Leitura exata | 0,548 | 115 recortes legíveis |
| **Produto** | **0,437** | supõe erros independentes |

O leitor domina a perda. Melhorar a triagem de 0,82 para 0,90 levaria o produto a 0,48. Melhorar o leitor de 0,55 para 0,80 levaria a 0,64.

**Por que estágios e não ponta a ponta:** não há decisão final rotulada por foto, o analista precisa do motivo da recusa, e a conta acima só existe porque cada estágio é medido sozinho.

## 4. Contrato de entrada

| Modelo | Tamanho (A x L) | Proporção | Normalização | Canais |
|---|---|---|---|---|
| Triagem | 480 x 360, nativo | Original | Média e desvio do ImageNet | RGB |
| Detector | 480 (lado maior) | Mantida, com preenchimento | 0 a 1 | RGB |
| Leitor | 32 x 128 | Mantida, completa com a cor da borda | Média e desvio do próprio recorte | Cinza |

**224 px na triagem:** empata na cena (F1 de 0,554 contra 0,550 da extração nativa) e perde nos defeitos (AP de 0,498 contra 0,509 na validação e 0,578 contra 0,607 no teste). A triagem nativa já custa só 2,7 ms, então não há motivo para reduzir.

## 5. Espinha dorsal

| Rede | Escolhida | Descartada | Motivo |
|---|---|---|---|
| Triagem | MobileNetV3-Small, 932.201 parâmetros | ResNet-18, cerca de 11,7 M | 12 vezes maior, com 250 fotos de treino e CPU. **Não foi treinada**: é decisão de orçamento |
| Triagem | Ajuste fino | V0 (Laplaciano e histograma) | F1 da cena de 0,619 contra 0,281 na validação |
| Detector | YOLO11n, 2,6 M | Caixa média do treino | Acha o visor em 97,8% das fotos contra 5,2% |
| Detector | YOLO11n | SSDlite do `torchvision` | **Não foi treinado.** Tem licença permissiva e é o plano B (seção 13) |
| Leitor | CRNN + CTC, 1,72 M | TrOCR | O decodificador autoregressivo pode inventar uma sequência plausível, o pior erro para uma fatura. **Não foi medido** |

## 6. Cabeças

| Cabeça | Saídas | Ativação | Perda | Exclusivas? Por quê |
|---|---|---|---|---|
| Cena | 4 | softmax | `CrossEntropyLoss` | Sim, pela ordem de decisão do esquema |
| Defeitos | 5 | sigmoide | `BCEWithLogitsLoss` | Não: 162 das 500 fotos têm 2 ou mais |
| Detector | 3 classes por posição | sigmoide | BCE, CIoU e DFL | Não precisam ser: cada caixa é avaliada por classe |
| Leitor | 12 por passo | softmax | `CTCLoss` | Sim, por passo: 10 dígitos, espaço e branco |

As redes devolvem logits. O **branco** da CTC permite ler dígitos repetidos, como `00029`. O **espaço** separa o código de função da leitura (`03 007237`).

## 7. Desbalanceamento

| Cena | Fotos | Defeito | Fotos |
|---|---|---|---|
| digital | 349 | fora_de_foco | 200 |
| ciclometrico | 70 | reflexo | 132 |
| cena_ocorrencia | 57 | tampa_suja | 102 |
| nao_medidor | 24 | enquadramento | 97 |
| | | display_apagado | 17 |

Pesos por classe e `pos_weight` eram pendência do Lab 02 e foram testados. Na validação, o F1 da cena sobe de 0,550 para 0,569, mas o risco com 70% de cobertura piora de 0,102 para 0,167. **Não foram adotados.** O defeito `display_apagado` continua sem aprendizado útil: AP de 0,058 para uma prevalência de 0,040.

## 8. Capacidade e rótulos

| Rede | Rótulos de treino | Estratégia | Parâmetros treináveis |
|---|---|---|---|
| Triagem | 250 fotos | Cabeças primeiro, depois ajuste fino de 12 épocas, taxa 10 vezes menor no extrator | 932.201 (5.193 na extração) |
| Detector | 334 fotos, 831 caixas | Ajuste fino a partir do COCO, 60 épocas | 2,6 M |
| Leitor | 241 transcritos, 862 pseudo-rótulos e sintéticos sem limite | Do zero, 6.000 passos | 1,72 M |

**Triagem, média de 3 sementes** (a regressão logística é determinística):

| Candidato | F1 da cena, val / teste | AP dos defeitos, val / teste | Risco com 70% de cobertura, val / teste |
|---|---|---|---|
| **Ajuste fino (escolhido)** | 0,619 ± 0,026 / 0,573 ± 0,051 | 0,526 ± 0,005 / 0,608 ± 0,002 | 0,102 / 0,083 |
| Extração | 0,550 ± 0,005 / 0,602 ± 0,020 | 0,509 ± 0,004 / 0,607 ± 0,002 | 0,102 / 0,102 |
| Extração ponderada | 0,569 ± 0,012 / 0,593 ± 0,019 | 0,512 ± 0,001 / 0,634 ± 0,001 | 0,167 / 0,155 |
| Características + regressão logística | 0,647 / 0,657 | 0,498 / 0,561 | 0,114 / 0,136 |
| V0 + regressão logística | 0,281 / 0,293 | 0,360 / 0,425 | 0,591 / 0,511 |

O ajuste fino venceu pelo critério fixado antes (F1 + AP na validação, entre as redes de duas cabeças). No teste, o F1 dele fica **abaixo** da extração, dentro do ruído. A regressão logística continua melhor na cena.

## 9. Confiança e recusa

- **Regra:** responder só com confiança acima do limiar. Temperatura e limiares saem da validação.
- **Meta (hipótese do grupo, não validada pelo cliente):** cobertura ≥ 70% com risco ≤ 5%.

| Saída | Cobertura, val | Risco, val | Cobertura, teste | Risco, teste |
|---|---|---|---|---|
| Cena | 0,504 | 0,048 | 0,568 | 0,042 |
| Detector + leitor | 0,059 | 0,000 | 0,024 | 0,324 (discordância, ver abaixo) |

**A meta não é atingida.** Na cena, o risco de 5% se mantém no teste, mas com metade das fotos. No leitor, quase tudo vai para revisão.

**Decisão completa da triagem.** Foto aproveitável = medidor identificável sem nenhum defeito.

| Conjunto | Aproveitáveis | AUC | Aceitas (erradas) | Reprovadas (erradas) | Revisar |
|---|---|---|---|---|---|
| Validação | 23 de 125 | 0,901 | 3 (0) | 83 (4) | 31% |
| Teste | 30 de 125 | 0,877 | 4 (0) | 79 (5) | 34% |

A triagem serve para **reprovar**: tira 63% das fotos do teste, com 5 erros em 79. Para aceitar sozinha, não serve.

**Calibração.** Na cena, T fica entre 1,36 e 1,43: a rede é confiante demais. O ECE médio do teste cai de 0,073 para 0,056, e o da validação não muda (0,076 e 0,075). O leitor não foi calibrado: o ECE dele vai de 0,14 a 0,18, e a confiança alta ainda erra.

## 10. Aumento de dados

| Transformação | Modelo | Muda o rótulo? |
|---|---|---|
| Rotação de 5°, translação de 5%, escala de 10% | Triagem | Pode mudar `enquadramento`; risco aceito, não medido |
| Brilho e contraste | Triagem, leitor | Não |
| Mosaico, escala e cor do YOLO | Detector | Não |
| Rotação de 4°, deslocamento e desfoque leve | Leitor | Não |
| Displays sintéticos de 7 segmentos | Leitor | O rótulo é gerado junto |
| Desfoque | **Proibido na triagem** | Sim: cria `fora_de_foco` |
| Espelhamento | **Proibido em todas** | Sim: inverte dígitos |

## 11. Partição

Por lote: treino em 20 e 21/05, validação em 22/05 e teste em 03/07/2026.

| Universo | Fotos (no CSV) | Ids de leitura | Medidores | Em 2 ou mais conjuntos |
|---|---|---|---|---|
| Triagem | 500 (460) | 460 | 510 | **0** |
| Detector | 500 (447) | 447 | 488 | **0** |
| Leitor | 1.670 (1.670) | 1.670 | 1.856 | **0** |
| Base inteira | 11.474 | 11.474 | 12.609 | **0** |

O projeto GridVision divide por medidor. Nesta entrega vale a regra do Lab 02, por lote. Por isso os pesos do app não foram reaproveitados: eles viram fotos de 22/05.

**Limites:** as fotos sem linha no CSV só podem ser conferidas pelo lote. O teste de 03/07 não tem caixas nem transcrições. Os recortes de treino do leitor foram cortados pelo detector v0, que viu 22/05; isso afeta o corte, não os rótulos.

## 12. Sanidade

| Verificação | Triagem | Leitor |
|---|---|---|
| Formas | 480x360 → 15x12x576 → 576 → 4 e 5 | 32x128 → 192x2x32 → 32 passos x 256 → 12 |
| Perda inicial | CE de 1,380 a 1,384 (ln 4 = 1,386); BCE de 0,689 a 0,697 (ln 2 = 0,693) | 9,04 (8,98 com saída uniforme) |
| Sobreajuste de 16 exemplos reais | 2,06 → 0,0018 | 0,0103, 16 de 16 textos certos |
| Baseline | V0 e regressão logística | PP-OCR pronto |

No detector, a conferência é a curva de treino: mAP50 de 0,447 na 1ª época para 0,949 na última, com a perda de validação estável a partir da 43ª.

## 13. Implantação

| Rede | p50 / p95 (CPU, 1 foto) | Formato | Diferença máxima para o PyTorch |
|---|---|---|---|
| Triagem | 2,7 / 2,8 ms | ONNX, 3,7 MB | 1,3e-5 |
| Detector | 27,6 / 28,6 ms | PyTorch | não exportado nesta entrega |
| Leitor | 1,7 / 1,8 ms | ONNX, 6,9 MB | 8,9e-6 |

- **Volume:** cerca de 3.100 fotos por extração. Detector e leitor levaram 29 ms por foto no lote de 03/07, ou seja, perto de 1,5 minuto por lote. A CPU é um Ryzen 5 5600X; a do analista pode ser mais lenta.
- **Licenças:** o YOLO11 da Ultralytics é AGPL-3.0. Entregar ao cliente exige abrir o código do produto ou comprar a licença comercial. A alternativa é treinar o SSDlite do `torchvision` (BSD-3) com as mesmas 500 fotos. Os termos dos pesos do ImageNet e do COCO ainda precisam ser verificados.

## 14. O que decidimos não fazer

| Não fizemos | Por quê |
|---|---|
| Pôr o leitor próprio no lugar do PP-OCR | Não vence o OCR (0,510 ± 0,045 contra 0,565) |
| Somar os dois leitores por concordância | O GridVision testou em 20/11 e criou Confere errado |
| Ler o número do medidor | Não há transcrição da placa |
| Ponta a ponta | Não há decisão final rotulada |
| Treinar SSDlite, ResNet-18 e TrOCR | Tempo; a comparação ficou por custo e modo de erro |
| Anotar o lote de 03/07 | É o próximo passo: sem isso, o teste do leitor é só concordância |
| Reaproveitar os pesos do app | Vazamento da validação (seção 11) |
