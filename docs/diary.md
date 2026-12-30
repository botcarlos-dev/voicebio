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

## Dia 5: 30-12-2026
- XTTS v2 (coqui-tts) num venv separado (.venv-tts) para não afetar as dependências do sistema.
- 20 frases clonadas a partir de um clip de ~10 s da vítima (pior caso: mesmo canal do enrolamento).
- Resultados em results/tts.json.

## Dia 5: 30-12-2026
- XTTS v2 (coqui-tts) num venv separado (.venv-tts) para não afetar as dependências do sistema.
- 20 frases clonadas a partir de um clip de ~10 s da vítima (pior caso: mesmo canal do enrolamento).
- Resultados em results/tts.json.
