# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Os inscritos do ENEM 2023 podem ser reidentificados?
# ## A técnica de Rocher, Hendrickx e de Montjoye (2019), com o código dos autores, aplicada aos microdados do INEP
#
# **Ponderada · Privacidade de dados · Vinicius Testa Passos · dezembro de 2026**
#
# Este notebook refaz a análise do artigo *Estimating the success of re-identifications in incomplete datasets using
# generative models* (Nature Communications 10, 3069, 2019) numa base pública brasileira: os **microdados do ENEM 2023**.
# A cópula gaussiana é ajustada com o **código publicado pelos autores** (`pycorrectmatch` → `CorrectMatch.jl` 1.4.1),
# adaptado em quatro pontos descritos na Seção 0.
#
# **Cuidado ético.** O objetivo é medir o risco, não descobrir quem é alguém. Nenhuma célula mostra um registro real com
# seus atributos, nenhuma nota ou renda é associada a um perfil, e nenhum registro é cruzado com fonte externa. Todas as
# saídas são contagens, proporções e um perfil **sintético** sorteado do modelo.
#
# Roteiro: **0** configuração e o código oficial · **1** a base e a justificativa · **2** o quase-identificador ·
# **A** o argumento de quem publica · **B** unicidade estimada × real · **B'** robustez · **C** avaliação de κ ·
# **D** mais atributos · **E** generalizações · **F** o risco de publicar a base · Apêndice ADULT.

# %% [markdown]
# ## 0. Configuração e o código oficial do artigo
#
# Os autores publicaram o método como `CorrectMatch.jl` (Julia, GPL-3.0) e um invólucro Python, `pycorrectmatch`, que
# chama o Julia via `juliacall`. Instalação usada aqui (Python 3.12):
#
# ```
# uv venv --python 3.12 .venv
# uv pip install git+https://github.com/imperial-aisp/pycorrectmatch numpy pandas scipy scikit-learn matplotlib jupyter
# ```
#
# Na primeira importação, o `juliacall` baixa o Julia e instala o `CorrectMatch` 1.4.1 sozinho.
#
# **O que o código oficial faz.** `fit_mle` estima cada marginal pela frequência das categorias na amostra. Cada
# correlação σᵢⱼ é ajustada por bisseção, até que a informação mútua ajustada de 10 mil pares simulados da cópula
# coincida com a da amostra. A matriz é então projetada nas semidefinidas positivas. `rand(G, n)` sorteia uma
# população sintética. `smooth_weight` calcula a probabilidade q(x) da célula de um registro como a média de 100
# posições aleatórias da célula no espaço latente, cada uma integrada pelo algoritmo de Genz (`mvndst`). Daí saem
# ξ = (1−q)^(n−1) e κ = [1−(1−q)^n]/(n·q).
#
# **O que adaptamos, e por quê:**
# 1. **Codificação pelo posto de frequência.** O `CorrectMatch` monta cada marginal com as contagens **em ordem
#    decrescente** (`sort!(cm; rev=true)` em `Marginal.jl`): a categoria k do modelo é a k-ésima mais frequente. A
#    entrada via `DataFrame` codifica os níveis em ordem alfabética, e com isso o modelo atribui a frequência de uma
#    categoria a outra. Por isso recodificamos cada coluna pelo seu posto de frequência **na amostra** (1 = mais
#    frequente) e usamos a entrada matricial. Mais abaixo verificamos que as marginais sorteadas batem com as da amostra.
# 2. **Reprodutibilidade.** O código usa o gerador aleatório do Julia sem semente. Fixamos `Random.seed!` antes de cada
#    ajuste, de cada sorteio e de cada registro.
# 3. **Um único q por registro.** `individual_uniqueness` e `individual_correctness` sorteiam as 100 posições cada uma por
#    conta própria. Chamamos `smooth_weight` uma vez e calculamos ξ e κ do mesmo q, com `log1p`/`expm1`.
# 4. **Paralelismo.** Os ajustes rodam em threads do Julia. O `mvndst` (Fortran) guarda estado interno e não é seguro em
#    threads, então q(x) é calculado em processos Julia separados (`Distributed`). A semente vai por registro, para que o
#    resultado não dependa de qual processo atendeu cada registro.

# %%
import os
os.environ.setdefault('PYTHON_JULIACALL_THREADS', '8')
os.environ.setdefault('PYTHON_JULIACALL_HANDLE_SIGNALS', 'yes')

import time, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

import correctmatch                     # carrega o Julia e o CorrectMatch.jl
from juliacall import Main as jl

T0 = time.time()
pd.set_option('display.width', 160)
RAIZ = Path('.')
FIG, TAB = RAIZ / 'relatorio' / 'figuras', RAIZ / 'relatorio' / 'tabelas'
FIG.mkdir(parents=True, exist_ok=True); TAB.mkdir(parents=True, exist_ok=True)
print('Julia', jl.seval('VERSION'), '| CorrectMatch', jl.seval('pkgversion(CorrectMatch)'),
      '| threads', jl.seval('Threads.nthreads()'))

# %%
jl.seval("""
using Random, Statistics, LinearAlgebra, Distributed
const CM = CorrectMatch

# população sintética -> fração de únicos e correção média (classes / n)
function metricas(X::AbstractMatrix)
    d = Dict{UInt,Int}()
    for i in axes(X, 1)
        h = hash(view(X, i, :)); d[h] = get(d, h, 0) + 1
    end
    (count(==(1), values(d)) / size(X, 1), length(d) / size(X, 1))
end

modelo_independente(G) = CM.Copula.GaussianCopula(
    CM.Copula.PDMat(Matrix(1.0I, length(G.marginals), length(G.marginals))), G.marginals)

function ajustar(X::AbstractMatrix, seed::Integer)
    Random.seed!(seed)
    CM.fit_mle(CM.GaussianCopula, Matrix{Int}(X))
end

# um experimento por amostra, em paralelo (threads): ajusta só na amostra e sorteia n pessoas
function experimentos(amostras::Vector, n::Integer, seeds::AbstractVector{<:Integer})
    res = zeros(length(amostras), 3)
    Threads.@threads for k in eachindex(amostras)
        G = ajustar(amostras[k], seeds[k])
        Random.seed!(seeds[k] + 1)
        res[k, 1], res[k, 2] = metricas(rand(G, n))
        res[k, 3] = metricas(rand(modelo_independente(G), n))[1]
    end
    res
end

sortear(G, n::Integer, seed::Integer) = (Random.seed!(seed); rand(G, n))
sigma(G) = Matrix(G.Σ)
""")

N_PROC = 10
jl.seval(f'nprocs() == 1 && addprocs({N_PROC}; exeflags="--project=$(dirname(Base.active_project()))")')
jl.seval("""
@everywhere using CorrectMatch, Statistics, Random
@everywhere function q_registro(G, x::Vector{Int}, seed::Int)
    Random.seed!(seed)
    mean(CorrectMatch.Individual.smooth_weight(G, x; iter=100))
end
q_registros(G, X::AbstractMatrix, base::Integer) =
    (Xj = Matrix{Int}(X); pmap(i -> q_registro(G, Xj[i, :], Int(base) + i), axes(Xj, 1)))
""")
print('processos para o Genz:', jl.seval('nworkers()'))


# %%
def mapa_frequencia(am, qi):
    """Adaptação 1: posto de frequência de cada categoria na amostra (1 = mais frequente)."""
    return {a: {v: k + 1 for k, v in enumerate(am[a].value_counts(sort=True).index)} for a in qi}

def codificar(df, mapas, qi):
    """Matriz inteira com os postos; 0 marca categoria que não aparece na amostra."""
    return np.column_stack([df[a].map(mapas[a]).fillna(0).astype(np.int64).to_numpy() for a in qi])

def ajustar(X, seed):
    return jl.ajustar(X, int(seed))

def sortear(G, n, seed):
    return np.asarray(jl.sortear(G, int(n), int(seed)))

def unicidade(X):
    _, inv, cnt = np.unique(X, axis=0, return_inverse=True, return_counts=True)
    return float((cnt[inv.ravel()] == 1).mean())

def q_individual(G, X, base):
    return np.asarray(jl.q_registros(G, X, int(base)), dtype=float)

xi = lambda q, n: np.exp((n - 1) * np.log1p(-q))                   # chance de ninguém mais ter x
kappa = lambda q, n: -np.expm1(n * np.log1p(-q)) / (n * q)          # chance de o registro ser a pessoa procurada

def contagens(df, qi):
    """Tamanho da classe de equivalência de cada registro."""
    return df.groupby(qi, dropna=False)[qi[0]].transform('size').to_numpy()

def experimentos(amostras_X, n, seeds):
    r = np.asarray(jl.experimentos(jl.seval('Vector{Any}')([jl.Matrix(X) for X in amostras_X]), int(n),
                                   np.asarray(seeds, dtype=np.int64)))
    return pd.DataFrame(r, columns=['copula', 'correcao_copula', 'independente'])

# Formatação brasileira e números exportados para o relatório
NUM = {}
def br(x, casas=1, pct=True):
    s = f'{100 * x:.{casas}f}' if pct else f'{x:.{casas}f}'
    return s.replace('.', ',') + ('%' if pct else '')
def guarda(nome, valor, tipo='pct'):
    """tipo: 'pct' (53,7%), 'int' (32.618), 'dec3' (0,855) ou 'dec1' (120,4)."""
    NUM[nome] = (valor, tipo)
    return valor

# Gráficos: paleta categórica de referência (slots 1-3, validados todos os pares) e tinta neutra
COR = {'verdade': '#257de0', 'copula': '#f47230', 'independente': '#00b894', 'amostra': '#666666'}
plt.rcParams.update({'figure.dpi': 110, 'font.size': 10, 'axes.edgecolor': '#c2c2c2', 'axes.labelcolor': '#191919',
                     'xtick.color': '#666666', 'ytick.color': '#666666', 'axes.grid': True, 'grid.color': '#e7e7e7',
                     'grid.linewidth': 0.8, 'axes.spines.top': False, 'axes.spines.right': False,
                     'legend.frameon': False, 'lines.linewidth': 2, 'lines.markersize': 7})
def salva(fig, nome):
    fig.savefig(FIG / f'{nome}.pdf', bbox_inches='tight')
    plt.show()

# %% [markdown]
# ## 1. A base: microdados do ENEM 2023 (INEP)
#
# **Por que esta base atende aos três requisitos do enunciado:**
#
# * **Pública.** O INEP publica os microdados em transparência ativa, sem cadastro, em
#   `download.inep.gov.br/microdados/microdados_enem_2023.zip` (549 MB; o CSV tem 1,78 GB e 3.933.955 linhas).
# * **Registros individuais.** Uma linha por inscrito. A inscrição real é trocada por um número sequencial.
# * **Atributos que alguém conhece de outra pessoa.** Faixa etária (ano a ano entre 17 e 25), sexo, cor/raça,
#   estado civil, **município onde fez a prova**, tipo de escola, se já concluiu o ensino médio e em que ano, língua
#   estrangeira escolhida e número de pessoas que moram na casa. Colegas de escola, vizinhos, parentes, professores
#   e o RH de um primeiro emprego sabem quase tudo isso.
# * **Atributos sensíveis no mesmo registro.** As **cinco notas**, a presença em cada dia de prova, a **renda
#   familiar** (Q006), a escolaridade e a ocupação dos pais, os bens da casa. Uma reidentificação expõe tudo isso.
#
# **O próprio INEP reconhece o risco.** O Leia-me de 2023 justifica o "modelo simplificado" desde 2020 com a LGPD,
# lembrando que dado anonimizado é aquele cujo titular não pode ser identificado "considerando a utilização de meios
# técnicos razoáveis" (art. 5º, III) e que "a lei não define objetivamente o que são esforços razoáveis". As medidas
# foram: idade exata trocada por faixa etária, exclusão de `CO_ESCOLA`, dos municípios de nascimento e de residência e
# dos pedidos de atendimento especializado, e remoção dos participantes de provas com poucos inscritos. A partir de 2024
# o INEP passou a publicar participantes e resultados em arquivos separados, sem chave de ligação.
# **2023 é a última edição em que o perfil, as notas e a renda estão na mesma linha.** Este trabalho mede o risco que
# sobrou depois das medidas de 2020.
#
# **A população.** Tratamos como população os **9.639 inscritos que fizeram a prova em Roraima**, a menor UF do ENEM 2023,
# escolhida para que o notebook rode em poucos minutos. Note que o ENEM **não é uma amostra**: o
# arquivo traz 100% dos inscritos. O sorteio de 1% abaixo é o experimento do artigo (o atacante só vê 1%). No ENEM real
# o atacante vê tudo, e o risco é a própria unicidade na população (Seção F).

# %%
ZIP = RAIZ / 'dados' / 'brutos' / 'microdados_enem_2023.zip'
POP_CSV = RAIZ / 'dados' / 'populacao_enem2023_RR.csv'
UF = 'RR'
COLS = ['TP_FAIXA_ETARIA', 'TP_SEXO', 'TP_ESTADO_CIVIL', 'TP_COR_RACA', 'TP_NACIONALIDADE', 'TP_ST_CONCLUSAO',
        'TP_ANO_CONCLUIU', 'TP_ESCOLA', 'TP_DEPENDENCIA_ADM_ESC', 'CO_MUNICIPIO_PROVA', 'SG_UF_PROVA', 'TP_LINGUA',
        'TP_PRESENCA_CH', 'TP_PRESENCA_MT', 'Q001', 'Q002', 'Q005', 'Q006']

if not POP_CSV.exists():
    # leitura direta do zip, só com as colunas usadas (minimização: nada de notas, respostas ou inscrição)
    with zipfile.ZipFile(ZIP) as z, z.open('microdados_enem_2023/DADOS/MICRODADOS_ENEM_2023.csv') as f:
        partes, por_uf = [], pd.Series(dtype=float)
        for ch in pd.read_csv(f, sep=';', encoding='latin-1', usecols=COLS, dtype=str, chunksize=1_000_000):
            por_uf = por_uf.add(ch.SG_UF_PROVA.value_counts(), fill_value=0)
            partes.append(ch[ch.SG_UF_PROVA == UF])
    pop_bruta = pd.concat(partes, ignore_index=True)[COLS]
    pop_bruta.to_csv(POP_CSV, index=False)
    por_uf.astype(int).sort_values().to_csv(RAIZ / 'dados' / 'inscritos_por_uf_enem2023.csv', header=['inscritos'])

pop_bruta = pd.read_csv(POP_CSV, dtype=str)
por_uf = pd.read_csv(RAIZ / 'dados' / 'inscritos_por_uf_enem2023.csv', index_col=0).inscritos
N = guarda('N', len(pop_bruta), 'int')
print(f'inscritos no Brasil: {por_uf.sum():,} | população (prova em {UF}): {N:,}'.replace(',', '.'))
print(por_uf.head(8).to_string())

# %% [markdown]
# ## 2. O quase-identificador
#
# O critério: um conhecido sabe o atributo, e o atributo em si não é sensível (notas, renda e presença ficam de fora,
# porque são o que o atacante quer descobrir). O QI principal tem **10 atributos**:
#
# | atributo | coluna | categorias | quem sabe |
# |---|---|---|---|
# | faixa etária | `TP_FAIXA_ETARIA` | 20 (ano a ano de 17 a 25) | todos |
# | sexo | `TP_SEXO` | 2 | todos |
# | município da prova | `CO_MUNICIPIO_PROVA` | 7 em RR | vizinhos, colegas |
# | cor/raça | `TP_COR_RACA` | 6 | todos |
# | tipo de escola | `TP_ESCOLA` | 3 (pública, privada, não respondeu) | colegas, vizinhos |
# | situação do ensino médio | `TP_ST_CONCLUSAO` | 4 | colegas, família |
# | ano de conclusão | `TP_ANO_CONCLUIU` | 18 | colegas, RH (currículo) |
# | estado civil | `TP_ESTADO_CIVIL` | 5 | vizinhos, colegas |
# | língua estrangeira | `TP_LINGUA` | 2 (inglês, espanhol) | colegas de cursinho |
# | pessoas na casa | `Q005` | 1 a 20 | vizinhos, parentes |
#
# Valores ausentes viram a categoria "NA", porque é isso que o atacante vê. Escolaridade da mãe e do pai (`Q002`,
# `Q001`), nacionalidade e dependência administrativa da escola entram só na Parte D.

# %%
QI = ['TP_FAIXA_ETARIA', 'TP_SEXO', 'CO_MUNICIPIO_PROVA', 'TP_COR_RACA', 'TP_ESCOLA', 'TP_ST_CONCLUSAO',
      'TP_ANO_CONCLUIU', 'TP_ESTADO_CIVIL', 'TP_LINGUA', 'Q005']
EXTRAS = ['Q002', 'Q001', 'TP_NACIONALIDADE', 'TP_DEPENDENCIA_ADM_ESC']
NOME = {'TP_FAIXA_ETARIA': 'faixa etária', 'TP_SEXO': 'sexo', 'CO_MUNICIPIO_PROVA': 'município da prova',
        'TP_COR_RACA': 'cor/raça', 'TP_ESCOLA': 'tipo de escola', 'TP_ST_CONCLUSAO': 'situação do EM',
        'TP_ANO_CONCLUIU': 'ano de conclusão', 'TP_ESTADO_CIVIL': 'estado civil', 'TP_LINGUA': 'língua estrangeira',
        'Q005': 'pessoas na casa', 'Q002': 'escolaridade da mãe', 'Q001': 'escolaridade do pai',
        'TP_NACIONALIDADE': 'nacionalidade', 'TP_DEPENDENCIA_ADM_ESC': 'dependência da escola'}

pop = pop_bruta[QI + EXTRAS].fillna('NA').copy()
# atributos sensíveis: usados só em contagens agregadas
pop['tem_nota'] = (pop_bruta.TP_PRESENCA_CH == '1') | (pop_bruta.TP_PRESENCA_MT == '1')
pop['m_pop'] = contagens(pop, QI)
guarda('NumQI', len(QI), 'int')
pd.DataFrame({'categorias em RR': pop[QI + EXTRAS].nunique(), 'ausentes': pop_bruta[QI + EXTRAS].isna().mean().round(3)}
             ).rename(index=NOME)

# %% [markdown]
# ## A. O argumento de quem publica
#
# Sorteamos **1% da população (96 inscritos)**: é tudo o que o atacante tem. Contamos, para cada registro, quantas
# pessoas têm a mesma combinação dos 10 atributos, na amostra e na população.

# %%
FRAC, SEED = 0.01, 2023
amostra = pop.sample(frac=FRAC, random_state=SEED).copy()
n_am = guarda('nAmostra', len(amostra), 'int')
amostra['m_am'] = contagens(amostra, QI)
unic_am = amostra.m_am == 1
real = (amostra.m_pop == 1).to_numpy()

u_pop = guarda('unicPop', (pop.m_pop == 1).mean())
u_am = guarda('unicAmostra', unic_am.mean())
prec_regra = guarda('precRegra', real[unic_am].mean())
print(f'tamanho da amostra:                                 {n_am}')
print(f'únicos na amostra:                                  {br(u_am)}')
print(f'únicos na população (verdade):                      {br(u_pop)}')
print(f'dos únicos na amostra, únicos também na população:  {br(prec_regra)}')
print(f'registros em classes com menos de 5 pessoas (pop.): {br((pop.m_pop < 5).mean())}')
guarda('kmenorCincoPop', (pop.m_pop < 5).mean())

# %% [markdown]
# Quase todo registro é único **na amostra**, mas bem menos são únicos **na população**. A regra "achei um registro
# igual, então é a pessoa" erra muito, e é nisso que se apoia o argumento de que uma amostra protege. O artigo
# responde: **modele a população a partir da amostra**.
#
# ## B. Unicidade da população estimada só com a amostra
#
# Ajuste da cópula com o `fit_mle` oficial, só nos 96 registros (adaptação 1: postos de frequência). Depois
# sorteamos uma população sintética de N = 9.639 pessoas e contamos os únicos. O modelo **independente** usa as
# mesmas marginais com Σ = I.

# %%
mapas = mapa_frequencia(amostra, QI)
X_am = codificar(amostra, mapas, QI)
t = time.time()
G = ajustar(X_am, SEED)
print(f'ajuste: {time.time() - t:.0f} s')

# Verificação da adaptação 1: as marginais da população sintética reproduzem as da amostra
S = sortear(G, N, SEED + 1)
dif = max(np.abs(np.bincount(S[:, k], minlength=X_am[:, k].max() + 1)[1:] / N -
                 np.bincount(X_am[:, k], minlength=X_am[:, k].max() + 1)[1:] / n_am).max() for k in range(len(QI)))
print(f'maior diferença entre frequência sintética e da amostra: {dif:.3f}')

u_cop = guarda('unicCopula', unicidade(S))
u_ind = guarda('unicIndep', unicidade(sortear(jl.modelo_independente(G), N, SEED + 2)))
corr_real = guarda('correcaoReal', pop.groupby(QI).ngroups / N)
corr_cop = guarda('correcaoCopula', jl.metricas(jl.Matrix(S))[1])
tab_b = pd.DataFrame({'únicos na população': [u_pop, u_am, u_ind, u_cop]},
                     index=['verdade (população)', 'únicos na amostra', 'atributos independentes (Σ = I)',
                            'cópula gaussiana, só com a amostra'])
print(tab_b.map(br).to_string())
print(f'\ncorreção média (classes / N): real {br(corr_real)} | estimada {br(corr_cop)}')

# %%
Sig = pd.DataFrame(np.asarray(jl.sigma(G)), index=[NOME[a] for a in QI], columns=[NOME[a] for a in QI])
Sig.round(2)

# %% [markdown]
# A matriz Σ carrega as dependências que o modelo independente ignora: situação do ensino médio e ano de conclusão
# (quem ainda cursa não tem ano de conclusão), faixa etária e ano de conclusão, faixa etária e estado civil. Sem elas,
# o modelo inventa combinações que não existem e superestima a unicidade.
#
# ## B'. Robustez: 20 sorteios em quatro frações (extra)
#
# Um único sorteio pode ter sorte. Como no artigo (Tabela 1 e Fig. 2), repetimos o experimento com 8 amostras
# independentes para cada fração (1% e 5%) e medimos o **erro absoluto médio (MAE)** da unicidade estimada. Os ajustes rodam
# em paralelo nas threads do Julia.

# %%
FRACOES, R = [0.01, 0.05], 8
linhas, amostras_X, chaves = [], [], []
for f in FRACOES:
    for r in range(R):
        am = pop.sample(frac=f, random_state=1000 * int(f * 1000) + r)
        amostras_X.append(codificar(am, mapa_frequencia(am, QI), QI))
        chaves.append((f, r, len(am), (contagens(am, QI) == 1).mean()))
t = time.time()
res = experimentos(amostras_X, N, [50_000 + i for i in range(len(amostras_X))])
print(f'{len(amostras_X)} ajustes em {time.time() - t:.0f} s')
rob = pd.concat([pd.DataFrame(chaves, columns=['fracao', 'rep', 'n', 'amostra']), res], axis=1)
rob['erro'] = rob.copula - u_pop
resumo_rob = rob.groupby('fracao').agg(n=('n', 'first'), unic_amostra=('amostra', 'mean'),
                                         copula_media=('copula', 'mean'), copula_dp=('copula', 'std'),
                                         vies=('erro', 'mean'), mae=('erro', lambda e: e.abs().mean()),
                                         mae_dp=('erro', lambda e: e.abs().std()),
                                         mae_indep=('independente', lambda v: (v - u_pop).abs().mean()))
for f, nome in zip(FRACOES, ['MaeUm', 'MaeCinco']):
    guarda(nome, resumo_rob.loc[f, 'mae'], 'dec3'); guarda(nome + 'Dp', resumo_rob.loc[f, 'mae_dp'], 'dec3')
guarda('VieisUm', resumo_rob.loc[0.01, 'vies'], 'dec3'); guarda('MaeIndepUm', resumo_rob.loc[0.01, 'mae_indep'], 'dec3')
resumo_rob.round(3)

# %%
fig, ax = plt.subplots(figsize=(7, 3.6))
rng = np.random.default_rng(0)
for i, f in enumerate(FRACOES):
    v = rob[rob.fracao == f]
    ax.scatter(i + rng.uniform(-0.12, 0.12, len(v)) - 0.18, v.copula, s=22, color=COR['copula'],
               edgecolor='white', linewidth=0.8, zorder=3, label='cópula (cada sorteio)' if i == 0 else None)
    ax.scatter(i + rng.uniform(-0.12, 0.12, len(v)) + 0.18, v.independente, s=22, color=COR['independente'],
               edgecolor='white', linewidth=0.8, zorder=3, label='atributos independentes' if i == 0 else None)
ax.axhline(u_pop, color=COR['verdade'], lw=2, zorder=2)
ax.text(len(FRACOES) - 0.5, u_pop, f'verdade: {br(u_pop)}', color='#191919', va='bottom', ha='right', fontsize=9)
ax.set_xticks(range(len(FRACOES)), [f'{br(f, 1)}\n(n = {int(round(f * N))})' for f in FRACOES])
ax.set_xlabel('fração da população na amostra')
ax.set_ylabel('únicos na população')
ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda y, _: br(y, 0)))
ax.set_ylim(0, 1); ax.legend(loc='upper right', ncol=2, fontsize=9)
ax.set_title('Unicidade estimada em 8 sorteios por fração', loc='left', fontsize=11)
salva(fig, 'robustez')

# %% [markdown]
# ## C. A chance de cada reidentificação estar certa (avaliação de κ)
#
# Para cada registro x, q(x) vem do `smooth_weight` oficial, e com ele ξ(x) e κ(x) para n = N. A verdade é
# κ_real = 1/m, em que m é o número de pessoas da população com os mesmos 10 atributos.
#
# Avaliamos em dois protocolos:
# * **o da aula:** os 96 registros da própria amostra, que é o que o atacante tem nas mãos;
# * **o do artigo:** 300 registros da população **fora da amostra** ("to avoid overfitting", Fig. 2a). Registros com
#   alguma categoria que não aparece na amostra não têm q(x) definido e ficam de fora (contamos quantos).

# %%
def avalia(df, q, n=N):
    """Métricas de ξ e κ contra a verdade (m_pop)."""
    r = (df.m_pop == 1).to_numpy()
    x, k = xi(q, n), kappa(q, n)
    alto, xalto = k >= 0.95, x > 0.95
    return dict(registros=len(df), auc=roc_auc_score(r, x), n_k95=int(alto.sum()), prec_k95=r[alto].mean(),
                fdr_xi95=1 - r[xalto].mean(), n_xi95=int(xalto.sum()),
                kappa_est=k.mean(), kappa_real=(1 / df.m_pop).mean(),
                mae_kappa=np.abs(k - 1 / df.m_pop.to_numpy()).mean())

t = time.time()
amostra['q'] = q_individual(G, X_am, 1_000_000)
amostra['xi'], amostra['kappa'] = xi(amostra.q, N), kappa(amostra.q, N)
amostra['kappa_real'] = 1 / amostra.m_pop
print(f'q(x) da amostra: {time.time() - t:.0f} s')

# protocolo do artigo: 1.000 registros de fora da amostra
fora = pop.drop(amostra.index)
X_fora_all = codificar(fora, mapas, QI)
validos = (X_fora_all > 0).all(1)
teste = fora[validos].sample(300, random_state=SEED).copy()
guarda('foraSemCodigo', 1 - validos.mean())
t = time.time()
teste['q'] = q_individual(G, codificar(teste, mapas, QI), 2_000_000)
print(f'q(x) de 1.000 registros de teste: {time.time() - t:.0f} s '
      f'({br(1 - validos.mean())} da população fora da amostra tem categoria ausente nela)')

aval = pd.DataFrame({'aula: registros da amostra': avalia(amostra, amostra.q.to_numpy()),
                     'artigo: 300 de fora da amostra': avalia(teste, teste.q.to_numpy())}).T
for c, nome in [('auc', 'AucAula'), ('n_k95', 'NkAula'), ('prec_k95', 'PrecAula'), ('fdr_xi95', 'FdrAula'),
                ('kappa_est', 'KestAula'), ('kappa_real', 'KrealAula')]:
    tp = 'int' if nome.startswith('Nk') else ('dec3' if nome.startswith(('Auc', 'Kest', 'Kreal')) else 'pct')
    guarda(nome, aval.iloc[0][c], tp); guarda(nome.replace('Aula', 'Artigo'), aval.iloc[1][c], tp)
aval.round(3)

# %%
faixas = pd.cut(amostra.kappa, [0, 0.5, 0.8, 0.95, 1.0001], right=False,
                labels=['abaixo de 0,5', '0,5 a 0,8', '0,8 a 0,95', '0,95 ou mais'])
calib = amostra.groupby(faixas, observed=False).agg(registros=('kappa', 'size'), kappa_estimado=('kappa', 'mean'),
                                                     kappa_real=('kappa_real', 'mean'),
                                                     unicos_de_fato=('m_pop', lambda m: (m == 1).mean()))
print(f'AUC de ξ para prever "único na população": {aval.iloc[0].auc:.3f}')
print(f'κ ≥ 0,95: {int(aval.iloc[0].n_k95)} de {n_am} registros; únicos de fato entre eles: {br(aval.iloc[0].prec_k95)}')
print(f'regra "único na amostra": {br(prec_regra)}')
calib.round(3)

# %% [markdown]
# **Repetição em mais sorteios.** AUC, precisão e calibração de um único sorteio também podem ter sorte. Repetimos o
# protocolo da aula em mais 2 amostras de 1%, com ajuste próprio em cada uma.

# %%
rep_c, calib_todos = [], [amostra.assign(sorteio=0)[['kappa', 'kappa_real', 'm_pop', 'sorteio']]]
rep_c.append(dict(sorteio=0, **avalia(amostra, amostra.q.to_numpy())))
for r in range(1, 3):
    am = pop.sample(frac=FRAC, random_state=SEED + 100 * r).copy()
    mp = mapa_frequencia(am, QI); Xr = codificar(am, mp, QI)
    Gr = ajustar(Xr, SEED + 100 * r)
    qr = q_individual(Gr, Xr, 3_000_000 + 10_000 * r)
    rep_c.append(dict(sorteio=r, **avalia(am, qr)))
    calib_todos.append(pd.DataFrame({'kappa': kappa(qr, N), 'kappa_real': 1 / am.m_pop.to_numpy(),
                                     'm_pop': am.m_pop.to_numpy(), 'sorteio': r}))
rep_c = pd.DataFrame(rep_c).set_index('sorteio')
calib_todos = pd.concat(calib_todos, ignore_index=True)
for c, nome in [('auc', 'AucRep'), ('prec_k95', 'PrecRep'), ('n_k95', 'NkRep'), ('kappa_est', 'KestRep'),
                ('kappa_real', 'KrealRep')]:
    tp = 'dec1' if nome.startswith('Nk') else ('dec3' if nome.startswith(('Auc', 'Kest', 'Kreal')) else 'pct')
    guarda(nome, rep_c[c].mean(), tp); guarda(nome + 'Dp', rep_c[c].std(), tp)
print(f'em 3 sorteios: AUC {rep_c.auc.mean():.3f} ± {rep_c.auc.std():.3f} | '
      f'precisão em κ ≥ 0,95: {br(rep_c.prec_k95.mean())} ± {br(rep_c.prec_k95.std())} | '
      f'κ médio estimado {rep_c.kappa_est.mean():.3f} × real {rep_c.kappa_real.mean():.3f}')
rep_c.round(3)

# %%
cortes = np.linspace(0, 1, 11)
calib_todos['faixa'] = pd.cut(calib_todos.kappa, cortes, include_lowest=True)
cal = calib_todos.groupby('faixa', observed=True).agg(n=('kappa', 'size'), est=('kappa', 'mean'), real=('kappa_real', 'mean'))
fig, ax = plt.subplots(figsize=(4.6, 4.2))
ax.plot([0, 1], [0, 1], color='#c2c2c2', lw=1.2, ls='--', zorder=1)
ax.text(0.62, 0.66, 'calibração perfeita', rotation=42, color='#666666', fontsize=8.5)
ax.plot(cal.est, cal.real, color=COR['copula'], marker='o', markeredgecolor='white', markeredgewidth=1.5, zorder=3)
for _, l in cal.iterrows():
    ax.annotate(f'{int(l.n)}', (l.est, l.real), textcoords='offset points', xytext=(0, -14), ha='center',
                fontsize=7.5, color='#666666')
ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.02)
ax.set_xlabel('κ estimado pelo modelo (média da faixa)')
ax.set_ylabel('κ real = 1/m (média da faixa)')
ax.set_title('Calibração de κ, 3 amostras de 1%', loc='left', fontsize=11)
salva(fig, 'calibracao')

# %% [markdown]
# **C.2 O ataque, sem pessoa real.** O atacante conhece os 10 atributos de alguém, acha um registro compatível na amostra
# e lê o κ estimado. Para não expor ninguém, o perfil abaixo é **sorteado do modelo** (sintético) e só lemos o κ que o
# modelo daria. O que importa vem em agregado: quantos registros publicados o atacante consegue atribuir com confiança.

# %%
inv = {a: {k: v for v, k in mapas[a].items()} for a in QI}
x_sint = sortear(G, 20, 77)
q_sint = q_individual(G, x_sint, 4_000_000)
i = int(np.argmin(q_sint))  # o perfil sintético mais raro entre 50 sorteados
perfil = pd.Series({NOME[a]: inv[a][int(x_sint[i, k])] for k, a in enumerate(QI)}, name='perfil sintético')
print(perfil.to_string())
print(f'\nq(x) = {q_sint[i]:.2e} | ξ = {xi(q_sint[i], N):.3f} | κ = {kappa(q_sint[i], N):.3f}')

alto = amostra.kappa >= 0.95
guarda('NotaExpostaK', (alto & amostra.tem_nota).sum(), 'int')
print(f'\nNa amostra de 1%: {alto.sum()} registros com κ ≥ 0,95; {(alto & amostra.tem_nota).sum()} deles trazem as notas '
      f'(estiveram presentes) e todos trazem a faixa de renda familiar.')

# %% [markdown]
# ## D. Mais atributos (extra)
#
# Acrescentamos atributos ao QI um a um, da faixa etária até 14 atributos, e comparamos a unicidade real com a
# estimada a partir de uma amostra de 1% (1 sorteio por tamanho de QI, ajustados em paralelo).

# %%
ORDEM = QI + EXTRAS
ks, amostras_X, chaves = range(3, len(ORDEM) + 1), [], []
for k in ks:
    qk = ORDEM[:k]
    for r in range(1):
        am = pop.sample(frac=FRAC, random_state=SEED + r)
        amostras_X.append(codificar(am, mapa_frequencia(am, qk), qk)); chaves.append((k, r))
t = time.time()
resD = experimentos(amostras_X, N, [70_000 + i for i in range(len(amostras_X))])
print(f'{len(amostras_X)} ajustes em {time.time() - t:.0f} s')
resD[['atributos', 'rep']] = chaves
curva = resD.groupby('atributos')[['copula', 'independente']].mean()
curva.insert(0, 'real', [(contagens(pop, ORDEM[:k]) == 1).mean() for k in curva.index])
curva.insert(0, 'último atributo', [NOME[ORDEM[k - 1]] for k in curva.index])
guarda('unicDoze', curva.loc[12, 'real']); guarda('unicQuatorze', curva.loc[14, 'real'])
guarda('copulaQuatorze', curva.loc[14, 'copula'])
guarda('maeCurva', (curva.copula - curva.real).abs().mean(), 'dec3')
guarda('maeCurvaIndep', (curva.independente - curva.real).abs().mean(), 'dec3')
curva.round(3)

# %%
fig, ax = plt.subplots(figsize=(7, 3.8))
for c, rot in [('real', 'verdade (população)'), ('copula', 'cópula (amostra de 1%)'), ('independente', 'independentes')]:
    ax.plot(curva.index, curva[c], color=COR['verdade' if c == 'real' else c], marker='o',
            markeredgecolor='white', markeredgewidth=1.5, label=rot, zorder=3)
    ax.annotate(rot, (curva.index[-1], curva[c].iloc[-1]), textcoords='offset points', xytext=(8, 0),
                va='center', fontsize=8.5, color='#191919')
ax.axvline(len(QI), color='#c2c2c2', lw=1, ls=':')
ax.text(len(QI) + 0.1, 0.02, 'QI principal', fontsize=8, color='#666666')
ax.set_xticks(list(curva.index))
ax.set_xlabel('atributos no quase-identificador')
ax.set_ylabel('únicos na população')
ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda y, _: br(y, 0)))
ax.set_ylim(0, 1.03); ax.set_xlim(2.6, len(ORDEM) + 2.6)
ax.legend(loc='upper left', fontsize=9)
ax.set_title('Unicidade cresce com cada atributo conhecido', loc='left', fontsize=11)
salva(fig, 'atributos')

# %% [markdown]
# ## E. Efeito das generalizações (extra)
#
# Que medidas de proteção funcionam? Aplicamos generalizações **cumulativas** ao QI principal e repetimos todo o
# experimento em cada cenário: unicidade real e estimada (amostra de 1%), κ dos registros da amostra e a fração da
# população em classes com menos de 5 pessoas (o critério do k-anonimato com k = 5).
#
# | cenário | o que muda |
# |---|---|
# | G0 | QI original (o que o INEP publicou) |
# | G1 | faixa etária em 6 grupos: até 17, 18–19, 20–24, 25–30, 31–40, 41 ou mais |
# | G2 | + município da prova vira capital × interior |
# | G3 | + ano de conclusão em 4 grupos: não informado, 2022, 2019–2021, até 2018 |
# | G4 | + pessoas na casa com teto em "6 ou mais" |
# | G5 | + sem município |

# %%
def generaliza(df, nivel):
    g = df[QI].copy()
    if nivel >= 1:
        g['TP_FAIXA_ETARIA'] = pd.cut(df.TP_FAIXA_ETARIA.astype(int), [0, 2, 4, 9, 11, 13, 20],
                                      labels=['<=17', '18-19', '20-24', '25-30', '31-40', '41+']).astype(str)
    if nivel >= 2:
        g['CO_MUNICIPIO_PROVA'] = np.where(df.CO_MUNICIPIO_PROVA == '1400100', 'capital', 'interior')
    if nivel >= 3:
        g['TP_ANO_CONCLUIU'] = pd.cut(df.TP_ANO_CONCLUIU.astype(int), [-1, 0, 1, 4, 17],
                                      labels=['nao inf.', '2022', '2019-21', '<=2018']).astype(str)
    if nivel >= 4:
        g['Q005'] = np.minimum(df.Q005.astype(int), 6).astype(str)
    if nivel >= 5:
        g = g.drop(columns='CO_MUNICIPIO_PROVA')
    return g

cen = []
for nivel in range(6):
    gp = generaliza(pop, nivel); qg = list(gp.columns)
    gp['m_pop'] = contagens(gp, qg)
    am = gp.loc[amostra.index].copy()                 # a mesma amostra de 1% da Parte A
    mp = mapa_frequencia(am, qg); Xg = codificar(am, mp, qg)
    Gg = ajustar(Xg, SEED + nivel)
    qg_ = q_individual(Gg, Xg, 5_000_000 + 10_000 * nivel)
    k_ = kappa(qg_, N); r_ = (am.m_pop == 1).to_numpy()
    cen.append({'cenário': f'G{nivel}', 'real': (gp.m_pop == 1).mean(), 'copula': unicidade(sortear(Gg, N, 9 + nivel)),
                'classes < 5': (gp.m_pop < 5).mean(), 'κ ≥ 0,95 (amostra)': (k_ >= 0.95).mean(),
                'precisão em κ ≥ 0,95': r_[k_ >= 0.95].mean() if (k_ >= 0.95).any() else np.nan,
                'κ médio estimado': k_.mean(), 'κ médio real': (1 / am.m_pop).mean()})
cen = pd.DataFrame(cen).set_index('cenário')
for g in cen.index:
    guarda('unicReal' + g, cen.loc[g, 'real']); guarda('unicCop' + g, cen.loc[g, 'copula'])
    guarda('kCinco' + g, cen.loc[g, 'classes < 5']); guarda('kAlto' + g, cen.loc[g, 'κ ≥ 0,95 (amostra)'])
cen.round(3)

# %%
fig, ax = plt.subplots(figsize=(7, 3.6))
xs = np.arange(len(cen))
ax.bar(xs - 0.2, cen.real, width=0.36, color=COR['verdade'], label='verdade (população)', zorder=3)
ax.bar(xs + 0.2, cen.copula, width=0.36, color=COR['copula'], label='cópula (amostra de 1%)', zorder=3)
for x_, v in zip(xs, cen.real):
    ax.text(x_ - 0.2, v + 0.01, br(v, 0), ha='center', fontsize=8, color='#191919')
ax.set_xticks(xs, ['G0\noriginal', 'G1\nidade', 'G2\n+ capital/\ninterior', 'G3\n+ ano de\nconclusão',
                   'G4\n+ casa 6+', 'G5\n+ sem\nmunicípio'], fontsize=8.5)
ax.set_ylabel('únicos na população')
ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda y, _: br(y, 0)))
ax.legend(loc='upper right', fontsize=9)
ax.set_title('Generalizações cumulativas do quase-identificador', loc='left', fontsize=11)
salva(fig, 'generalizacoes')

# %% [markdown]
# ## F. O que isso diz sobre o risco de publicar a base
#
# O texto completo está no relatório em PDF. Os pontos centrais:
#
# 1. **A amostra não protege, e o ENEM nem é amostra.** Com só 1% dos inscritos, o modelo estima a unicidade da
#    população com erro de poucos pontos e aponta quais registros são únicos. No arquivo real, que traz 100% dos
#    inscritos, quem sabe os 10 atributos de alguém acerta com certeza em todos os registros únicos: κ = 1/m exato.
# 2. **As medidas de 2020 não bastam.** Mesmo com faixa etária no lugar da idade e sem município de residência,
#    boa parte dos inscritos de RR é única com atributos que um vizinho conhece. Com escolaridade dos pais,
#    a maioria é única. A faixa etária ano a ano entre 17 e 25 e o município da prova são os maiores vilões.
# 3. **O que funciona.** Generalizar idade, município e ano de conclusão derruba a unicidade, como mostra a Parte E. O
#    modelo serve para escolher a generalização olhando κ antes de publicar.
# 4. **A separação de 2024** impede ligar perfil e notas no mesmo arquivo. Mas o arquivo de participantes ainda junta o
#    perfil à renda familiar e ao questionário, e o risco de unicidade medido aqui continua valendo para ele.

# %% [markdown]
# ## Apêndice. O motor na base da aula (ADULT)
#
# Antes de confiar nos números do ENEM, rodamos o mesmo código na ADULT com a amostra publicada do laboratório.
# Para caber no tempo de execução, aqui só a unicidade. No desenvolvimento, o mesmo motor deu AUC 0,860,
# 197 registros com κ ≥ 0,95 e 77,2% de acerto, contra 0,855, 197 e 76,6% da aula.
# Referências: aula (verdade 53,7%, cópula 62,6%, independente 86,9%, AUC 0,855, 197 registros com κ ≥ 0,95 e 76,6%
# de acerto) e artigo (MAE de 0,027 ± 0,014 com 1%, Tabela 1).

# %%
A = RAIZ / 'dados' / 'adult'
pop_a = pd.read_csv(A / 'adult_populacao.csv'); am_a = pd.read_csv(A / 'amostra_publicada_1pct.csv')
QI_A = ['idade', 'sexo', 'raca', 'estado_civil', 'escolaridade', 'pais_origem', 'classe_trabalho',
        'relacao_familiar', 'ocupacao']
N_A = len(pop_a)
pop_a['m_pop'] = contagens(pop_a, QI_A)
am_a = am_a.merge(pop_a.groupby(QI_A).size().rename('m_pop').reset_index(), on=QI_A, how='left')
X_a = codificar(am_a, mapa_frequencia(am_a, QI_A), QI_A)
G_a = ajustar(X_a, 1)
reps_a = []
for r in range(8):
    s = pop_a.sample(frac=0.01, random_state=r)
    reps_a.append(codificar(s, mapa_frequencia(s, QI_A), QI_A))
res_a = experimentos(reps_a, N_A, [90_000 + r for r in range(8)])
u_real_a = (pop_a.m_pop == 1).mean()
adult = pd.Series({'únicos na população (verdade)': u_real_a,
                   'cópula, amostra da aula': unicidade(sortear(G_a, N_A, 2)),
                   'independente, amostra da aula': unicidade(sortear(jl.modelo_independente(G_a), N_A, 3)),
                   'MAE da unicidade, 8 amostras de 1%': (res_a.copula - u_real_a).abs().mean()})
for nome, v in [('AdultReal', u_real_a), ('AdultCopula', adult.iloc[1]), ('AdultIndep', adult.iloc[2]),
                ('AdultMae', adult.iloc[3]), ('AdultMaeDp', (res_a.copula - u_real_a).abs().std())]:
    guarda(nome, v, 'int' if nome == 'AdultNk' else ('dec3' if nome in ('AdultAuc', 'AdultMae', 'AdultMaeDp') else 'pct'))
adult.round(3)

# %% [markdown]
# O código oficial, com as adaptações, reproduz a aula: mesma verdade e mesmo modelo independente, cópula muito próxima. O MAE fica acima do valor do artigo para a ADULT, que usava
# outro conjunto de atributos. Com o motor conferido, os números do ENEM acima têm base.
#
# ## Exportação para o relatório
#
# Tabelas em LaTeX e cada número citado no PDF são gerados aqui, para que o relatório nunca tenha número digitado à mão.

# %%
def tex_num(v, tipo):
    if tipo == 'int':
        return f'{int(v):,}'.replace(',', '.')
    if tipo in ('dec3', 'dec1'):
        return f'{v:.{tipo[-1]}f}'.replace('.', ',')
    return br(v).replace('%', r'\%')

def macro(nome):
    trad = str.maketrans('0123456789', 'ABCDEFGHIJ')
    return nome.translate(trad).replace('_', '')

with open(RAIZ / 'relatorio' / 'numeros.tex', 'w') as f:
    f.write('% gerado por ponderada_enem.ipynb: não editar\n')
    for k, (v, tipo) in NUM.items():
        f.write(f'\\newcommand{{\\{macro(k)}}}{{{tex_num(v, tipo)}}}\n')

def tabela_tex(df, nome, fmt):
    cab = ' & '.join([''] + list(df.columns)) + r' \\'
    linhas = [' & '.join([str(i)] + [fmt(c, v) for c, v in zip(df.columns, l)]) + r' \\' for i, l in
              zip(df.index, df.itertuples(index=False))]
    corpo = '\n'.join([r'\begin{tabular}{l' + 'r' * len(df.columns) + '}', r'\toprule', cab, r'\midrule', *linhas,
                       r'\bottomrule', r'\end{tabular}'])
    (TAB / f'{nome}.tex').write_text(corpo.replace('%', r'\%').replace('≥', r'$\geq$').replace('κ', r'$\kappa$')
                                     .replace('Σ', r'$\Sigma$').replace('ξ', r'$\xi$'))

pct = lambda c, v: br(v) if pd.notna(v) else '--'
tabela_tex(tab_b.rename(columns={'únicos na população': 'únicos'}), 'unicidade', pct)
tabela_tex(resumo_rob.rename(index=lambda f: br(f, 1)).rename(columns={
    'n': 'n', 'unic_amostra': 'únicos na amostra', 'copula_media': 'cópula (média)', 'copula_dp': 'desvio',
    'vies': 'viés', 'mae': 'MAE', 'mae_dp': 'dp do MAE', 'mae_indep': 'MAE indep.'}), 'robustez',
    lambda c, v: str(int(v)) if c == 'n' else f'{v:.3f}'.replace('.', ','))
tabela_tex(calib.rename(columns={'registros': 'registros', 'kappa_estimado': 'κ estimado', 'kappa_real': 'κ real',
                                 'unicos_de_fato': 'únicos de fato'}), 'calibracao',
           lambda c, v: str(int(v)) if c == 'registros' else (br(v) if c == 'únicos de fato' else f'{v:.3f}'.replace('.', ',')))
tabela_tex(aval[['registros', 'auc', 'n_k95', 'prec_k95', 'fdr_xi95', 'kappa_est', 'kappa_real']].rename(columns={
    'registros': 'n', 'auc': 'AUC de ξ', 'n_k95': 'κ ≥ 0,95', 'prec_k95': 'precisão', 'fdr_xi95': 'FDR (ξ > 0,95)',
    'kappa_est': 'κ médio est.', 'kappa_real': 'κ médio real'}), 'avaliacao',
    lambda c, v: str(int(v)) if c in ('n', 'κ ≥ 0,95') else (br(v) if c in ('precisão', 'FDR (ξ > 0,95)') else f'{v:.3f}'.replace('.', ',')))
tabela_tex(curva.set_index('último atributo', append=True).reset_index(level=1).rename(
    columns={'último atributo': 'atributo acrescentado', 'real': 'verdade', 'copula': 'cópula',
             'independente': 'independente'}), 'atributos', lambda c, v: v if isinstance(v, str) else br(v))
tabela_tex(cen[['real', 'copula', 'classes < 5', 'κ ≥ 0,95 (amostra)', 'precisão em κ ≥ 0,95', 'κ médio estimado',
                'κ médio real']].rename(columns={'real': 'verdade', 'copula': 'cópula', 'κ ≥ 0,95 (amostra)': 'κ ≥ 0,95',
                                                  'precisão em κ ≥ 0,95': 'precisão', 'κ médio estimado': 'κ est.',
                                                  'κ médio real': 'κ real'}), 'generalizacoes',
           lambda c, v: (f'{v:.3f}'.replace('.', ',') if c.startswith('κ ') else br(v)) if pd.notna(v) else '--')
print(f'{len(NUM)} números e {len(list(TAB.glob("*.tex")))} tabelas exportados | tempo total: {(time.time() - T0) / 60:.1f} min')
