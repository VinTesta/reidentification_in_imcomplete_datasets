# Reidentificação em bases incompletas: ENEM 2023

Aplicação da técnica de Rocher, Hendrickx e de Montjoye (2019, *Nature Communications* 10, 3069) aos microdados do
ENEM 2023 (INEP), usando o código dos autores (`pycorrectmatch` → `CorrectMatch.jl` 1.4.1), com quatro adaptações.

- `ponderada_enem.ipynb`: notebook executado (fonte jupytext em `ponderada_enem.py`)
- `relatorio/relatorio.pdf`: relatório (figuras, tabelas e números gerados pelo notebook)

## Como reproduzir

1. Baixe `https://download.inep.gov.br/microdados/microdados_enem_2023.zip` para `dados/brutos/`.
2. `uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python git+https://github.com/imperial-aisp/pycorrectmatch numpy pandas scipy scikit-learn matplotlib jupyter jupytext`
3. `.venv/bin/jupyter nbconvert --to notebook --execute --inplace ponderada_enem.ipynb` (cerca de 9 min; o Julia é instalado na primeira execução)
4. `cd relatorio && pdflatex relatorio.tex && pdflatex relatorio.tex`

O objetivo é medir risco: nenhum registro é associado a uma pessoa real.
