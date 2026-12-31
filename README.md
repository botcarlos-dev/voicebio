# voicebio

Sistema biométrico de voz (verificação de orador) em Python.
Trabalho individual: eficácia, eficiência, segurança e privacidade.

## Estado
Em desenvolvimento. Ver docs/diary.md.

## Créditos de terceiros
- Deteção de spoofing: AASIST (clovaai/aasist, © NAVER Corp., licença MIT), pesos pré-treinados em ASVspoof 2019 LA.
  Clonar fora do projeto: `git clone https://github.com/clovaai/aasist.git ../third_party/aasist`
  (ou definir `AASIST_DIR`).
- Embeddings de voz: ECAPA-TDNN (SpeechBrain). Clonagem de voz para os ataques: XTTS v2 (coqui-tts), uso académico.
