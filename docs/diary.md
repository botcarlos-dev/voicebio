# Diário de desenvolvimento

## Dia 1 (21-12-2026)
- Modalidade escolhida: voz (verificação de orador), Python.
- Criado o repositório e a estrutura inicial.

## Dia 2-3: (26-12-2026 / 27-12-2026)
- Dataset: LibriSpeech dev-clean (calibração) e test-clean (resultado final), 40 oradores cada.
- Trials: 2000 genuínos + 2000 impostores por conjunto, impostores do mesmo género (seed 42).
- Modelo: ECAPA-TDNN pré-treinado (SpeechBrain), similaridade cosseno.
- dev: EER 1.75%. test (threshold do dev): FAR 1.2%, FRR 2.75%, accuracy 98.0%.
- Limitação: pares genuínos podem partilhar sessão/microfone, o que favorece a classe genuína.

## Dia 4-5: (28-12-2026 / 29-12-2026)
- Gravações próprias (3 enrolamento, 20 genuínas) e 20 replays (colunas do portátil + microfone).
- Resultados em results/replay.json.
- Limitação: enrolamento e testes na mesma sessão/microfone, o que favorece os genuínos.

## Dia 6: 30-12-2026
- XTTS v2 (coqui-tts) num venv separado (.venv-tts) para não afetar as dependências do sistema.
- 20 frases clonadas a partir de um clip de ~10 s da vítima (pior caso: mesmo canal do enrolamento).
- Resultados em results/tts.json.


## Dia 6-7: (30-12-2026 / 31-12-2026)
- Detetor pré-treinado como segunda barreira; threshold fixado só com áudio genuíno (percentil 1 do dev-clean).
- Genuíno LibriSpeech passa 99%, as minhas gravações 100%; replay passa 5% (1/20); TTS passa 80% (16/20).
- Limitações: n=20, uma voz; o replay pode ser detetado por degradação do canal; AASIST treinado em síntese antiga.

## Dia 7: (31-12-2026)
- Análise de sensibilidade (results/antispoof_sensitivity.json): o percentil 5% do áudio genuíno do dev-clean
  é o ponto de operação escolhido (rejeita ~5% dos genuínos), mas escolhido com os ataques de desenvolvimento à vista.
- Para validar sem enviesamento: 20 clones novos (frases diferentes, referência e2.wav).
  O threshold fica fixo no valor do percentil 5% e não é reajustado depois de ver estes resultados.

## 2027-01-01:
- Held-out (20 clones novos, referência e2, percentil 5% congelado): verificador aceita 100%, detetor deixa passar 50% (IC95% [30%, 70%]); sucesso do ataque combinado 50%.
- Nos clones de desenvolvimento o mesmo threshold dava 10%: o ponto de operação escolhido com os ataques à vista estava otimista.
- Mudaram referência e frases em simultâneo, pelo que não se isola a causa da diferença.
- Conclusão: o detetor reduz o sucesso do TTS de 100% para ~50%, sem o eliminar. Desafio-resposta não ajuda contra TTS (o clone fala qualquer frase); fica como trabalho futuro (detetor treinado com síntese moderna).
- API: verificação passa a exigir verificador E detetor; resposta só com aceite/rejeitado (sem score).
