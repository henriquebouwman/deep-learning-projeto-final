# Projeto Final de Deep Learning: GridVision (G4)

Integrantes: João Pedro Lins e Henrique Bouwman. Projeto com a Neoenergia Pernambuco.

**O sistema confere se a foto do medidor sustenta a leitura informada.** São três redes em sequência: uma triagem da foto, um detector do visor e um leitor dos dígitos.

## Resultado em uma tabela

| Rede | Resultado na validação (22/05) | Baseline | Conclusão |
|---|---|---|---|
| Triagem (MobileNetV3-Small) | F1 da cena 0,619 ± 0,026 | Laplaciano e histograma: 0,281 | Serve para reprovar foto ruim |
| Detector (YOLO11n) | mAP50 0,949; visor achado em 97,8% | Caixa média do treino: 5,2% | Pronto para uso |
| Leitor (CRNN + CTC) | Leitura exata 0,510 ± 0,045 | PP-OCR pronto: 0,565 | **Não vence o OCR pronto** |

Cascata com a semente 0: 0,816 x 0,978 x 0,548 = **0,437**. O leitor é o gargalo.

A meta do grupo, cobertura de 70% com risco de 5%, **não foi atingida**. Ela é uma hipótese nossa, não validada pelo cliente.

## Arquivos

| Arquivo | Conteúdo |
|---|---|
| [`ARQUITETURA.md`](ARQUITETURA.md) | Ficha de arquitetura, versão final |
| [`projeto_final.ipynb`](projeto_final.ipynb) | Todo o treino e toda a avaliação, executados do zero |
| [`rotulos/`](rotulos/) | Esquema, rótulos, caixas, kappa e prova da partição |
| [`src/`](src/) | Modelos, dados e métricas usados pelo notebook |
| [`USO-DE-IA.md`](USO-DE-IA.md) | Registro do uso de IA |

## Como reproduzir

1. Use Python 3.13 e rode `pip install -r requirements.txt`.
2. Defina `DADOS_NEOENERGIA` (pasta com os quatro lotes da base entregue à turma) e `GRIDVISION_DADOS`. Os dois ficam fora do repositório, porque são dados do cliente.
   - `GRIDVISION_DADOS` é a pasta de trabalho do projeto GridVision: anotações de caixas (`detector_v0/labels`), `yolo11n.pt`, recortes do visor e pseudo-rótulos (`leitor_digitos`) e o resultado do app no lote de 03/07 (`teste_temporal/resultados_app.csv`). Ela não é distribuída; sem ela o notebook não roda, e o que vale são as saídas já gravadas nele.
3. Rode *Reiniciar e executar tudo* no notebook. Leva 124 minutos em um Ryzen 5 5600X, sem GPU. Com `RAPIDO=1`, leva cerca de 8 minutos e serve só para testar o código.

## 1. Rótulos e partição

| Rótulo | Fotos | Quem fez |
|---|---|---|
| Cena e 5 defeitos | 500 | João e Henrique |
| Caixas de medidor, placa e visor | 500 | João (300 à mão e 200 corrigidas a partir do detector v0) |
| Transcrição do visor | 497 recortes | João, a partir do texto do PP-OCR |

**Kappa de Cohen, às cegas.** Na v1, 50 fotos; na v2, outras 30 depois de reescrever as definições.

| Classe | v1 | v2 | | Classe | v1 | v2 |
|---|---|---|---|---|---|---|
| cena (4 classes) | 0,718 | 0,917 | | reflexo | **0,337** | 0,815 |
| digital | 0,864 | 0,911 | | fora_de_foco | 0,634 | 0,714 |
| ciclometrico | 0,767 | 0,889 | | tampa_suja | 0,649 | 0,793 |
| cena_ocorrencia | **0,459** | 1,000 | | enquadramento | **0,389** | 0,712 |
| nao_medidor | **0,000** | 1,000 | | display_apagado | **0,370** | 0,783 |

O 1,000 de `cena_ocorrencia` e `nao_medidor` vem de **um caso cada** na v2 e não prova nada. As mudanças de definição estão em [`rotulos/esquema.md`](rotulos/esquema.md).

**Partição por lote:** treino em 20 e 21/05, validação em 22/05 e teste em 03/07. Nenhum id de leitura e nenhum medidor aparece em dois conjuntos, em nenhuma das três redes nem na base inteira.

## 2. Triagem

- **O ajuste fino foi escolhido na validação**, mas o F1 dele no teste (0,573) fica abaixo da extração (0,602). Com 125 fotos por conjunto, a diferença é ruído.
- **Uma regressão logística sobre as mesmas características ainda ganha na cena** (0,647 na validação e 0,657 no teste). Ela perde nos defeitos. Com 250 fotos, uma cabeça linear é concorrente séria.
- **Pesos por classe não compensaram:** o F1 sobe pouco e o risco com 70% de cobertura vai de 0,102 para 0,167.
- **Como filtro, funciona.** No teste, reprova 79 das 125 fotos com 5 erros, deixa 34% para o analista e aceita só 4.

## 3. Detector

| Classe | AP50 | AP50-95 | Precisão | Revocação |
|---|---|---|---|---|
| medidor | 0,963 | 0,748 | 0,953 | 0,932 |
| placa | 0,900 | 0,455 | 0,916 | 0,857 |
| visor | 0,985 | 0,664 | 0,964 | 0,971 |

No lote de 03/07 não há caixas. Conferimos só "tem medidor?" contra a cena rotulada: 94,4% de acerto em 125 fotos, sem queda em relação à validação (92,8%).

**Viés:** em 66 das 166 fotos de validação, as caixas partiram da sugestão do detector v0. Isso puxa o resultado para cima.

## 4. Leitor

| Leitor (115 recortes legíveis) | Texto exato | Leitura exata |
|---|---|---|
| PP-OCR pronto | 0,296 | **0,565** |
| CRNN + CTC, média de 3 sementes | 0,287 ± 0,038 | 0,510 ± 0,045 |

**Por que não venceu:**
- **Poucos dados reais:** 241 transcrições para uma rede treinada do zero. O PP-OCR vem treinado com muito mais texto.
- **Pseudo-rótulos fáceis:** só entram recortes que o OCR já lia certo, então ensinam pouco sobre os difíceis.
- **Comparação favorável ao OCR:** quem transcreveu partiu do texto dele.

**Os dois erram de formas diferentes.** O OCR perde dígitos (34 de 50 erros). O CRNN troca dígitos (24 de 52), o que é mais perigoso, porque a leitura errada parece normal. Na semente 0, só o CRNN acerta 27 recortes, só o OCR acerta 29 e os dois acertam 36.

**A confiança não basta para recusar bem.** Com risco de até 5%, o leitor responde só 5% dos recortes. Aqui, responder um recorte ilegível conta como erro.

## 5. Teste temporal: 2.795 fotos de 03/07

Não há transcrição manual deste lote. A referência é a leitura informada pelo leiturista, que também erra. O número abaixo é **concordância, não acerto**.

| Sistema | Concorda com o informado |
|---|---|
| Detector + CRNN | 18,6% |
| App atual (detector v0 + PP-OCR) | 26,2% |

- **A comparação favorece o app.** Entre várias leituras candidatas, ele prefere a que é igual à informada. O CRNN não vê a leitura informada.
- **A queda em relação à validação era esperada em parte.** Os recortes transcritos foram sorteados entre os que tinham boa chance de ser legíveis. O lote de 03/07 tem todas as fotos, e em 17% delas o detector não acha visor.
- **O limiar não se sustentou.** Ele tinha risco zero na validação, com só 9 recortes respondidos. Em 03/07, responde 2,4% das fotos e discorda do informado em 32% delas. Sem conferir essas fotos à mão, não sabemos quanto é erro do leitor e quanto é divergência real.
- **A triagem separa bem.** A concordância do CRNN vai de 7,2% no pior quarto das fotos para 37,1% no melhor.

## 6. Conclusões

1. **Triagem e detector se sustentam** em um lote de seis semanas depois, dentro do que dá para medir sem novos rótulos.
2. **A leitura é o gargalo.** Levar o leitor de 0,55 a 0,80 faria o produto da cascata subir de 0,44 para 0,64.
3. **O leitor próprio não deve substituir o PP-OCR hoje.**

**Próximos passos, em ordem:** transcrever uma amostra de 03/07; transcrever mais recortes difíceis para o treino; treinar o CRNN a partir de pesos já treinados em texto; trocar o YOLO por uma alternativa sem AGPL antes de entregar ao cliente.

## 7. Limites

- O teste da triagem já tinha sido visto no Lab 02. Nenhuma escolha desta entrega usou esse conjunto.
- A validação ajusta limiares e mede ao mesmo tempo, então os números dela são otimistas.
- O detector foi treinado com uma semente só.
- O detector acha o visor em 100% dos recortes legíveis da validação porque esses recortes já vieram de um detector.
- **Os rótulos de defeito misturam duas versões do esquema.** As 250 fotos não comuns da primeira rodada ficaram com as regras da v1; nelas, `reflexo` aparece em 32% das fotos de um rotulador e em 16% das do outro. Isso limita o AP dos defeitos. Detalhes em [`rotulos/esquema.md`](rotulos/esquema.md).
- Uma foto do treino está como `ciclometrico` com `display_apagado`, fora do esquema. Foi mantida para os rótulos baterem com as saídas do notebook.
- As fotos não estão em `rotulos/`, só os rótulos: são dados do cliente. O nome do arquivo em cada CSV identifica a foto na base.
- O enunciado do Lab 02 não tem bloco específico para o GridVision. Respondemos a parte comum.
