# Previsão de Preço de Carros Usados - Regressão Linear 🚗

Este repositório contém a resolução de um desafio prático de Machine Learning para a previsão do preço de venda de carros usados a partir de suas características técnicas e de mercado. 

O projeto foi estruturado utilizando a biblioteca **scikit-learn** para criar pipelines robustos de pré-processamento e treinamento de modelos de regressão, comparando diferentes abordagens de regularização (Ridge, Lasso) e transformações polinomiais em relação a um baseline estatístico.

---

## 📌 Objetivos do Projeto

- **Carregamento e Limpeza de Dados:** Tratamento de duplicidades e concepção de estratégias para dados ausentes.
- **Análise Exploratória de Dados (EDA):** Identificação de distribuições, detecção de outliers e análise de correlação entre as features.
- **Pipeline de Pré-processamento:** Uso de `ColumnTransformer` para automação de tarefas de imputação (mediana/moda), escala (`StandardScaler`) e codificação de variáveis categóricas (`OneHotEncoder`).
- **Construção de Modelos:** Implementação e treinamento do modelo de **Regressão Linear** clássico e comparação com modelos regularizados (**Ridge** e **Lasso**) e não-lineares (**Polynomial Features + Ridge**).
- **Validação Cruzada & Curvas de Aprendizagem:** Análise da estabilidade do modelo e do comportamento dos erros em relação ao tamanho da base de treino.

---

## 📊 O Dataset

O arquivo [`dataset_carros_usados_regressao_linear.csv`](dataset_carros_usados_regressao_linear.csv) contém 606 registros de veículos com as seguintes características:

| Coluna | Descrição | Tipo |
|---|---|---|
| `ano_fabricacao` | Ano de fabricação do veículo | Numérica (Inteiro) |
| `quilometragem` | Quilometragem total rodada (km) | Numérica (Real) |
| `potencia_cv` | Potência do motor (cv) | Numérica (Real) |
| `consumo_km_l` | Consumo médio de combustível (km/l) | Numérica (Real) |
| `numero_portas` | Número de portas (2 ou 4) | Numérica (Inteiro) |
| `marca` | Marca do veículo | Categórica (String) |
| `combustivel` | Tipo de combustível | Categórica (String) |
| `cambio` | Tipo de câmbio | Categórica (String) |
| **`preco_venda`** | **Variável Alvo** - preço de venda em R$ | Numérica (Real) |

*Nota: O dataset contém valores ausentes e registros duplicados intencionais para simular dados do mundo real.*

---

## 🛠️ Pipeline de Pré-processamento

Foi projetado um pipeline utilizando `scikit-learn` para tratar de forma limpa as colunas, evitando o vazamento de dados (*data leakage*):

```python
# Pré-processamento para variáveis numéricas
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Pré-processamento para variáveis categóricas
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])
```

---

## 📈 Resultados Obtidos

Os modelos foram avaliados no conjunto de teste (20% dos dados) com base nas métricas **MAE (Erro Médio Absoluto)**, **RMSE (Raiz do Erro Quadrático Médio)** e **R² (Coeficiente de Determinação)**.

| Modelo | MAE (R$) | RMSE (R$) | R² |
| :--- | :---: | :---: | :---: |
| **Baseline (DummyRegressor - Mean)** | R$ 15.291,31 | R$ 18.659,84 | -0.0011 |
| **Linear Regression** | R$ 3.004,76 | R$ 7.292,59 | 0.8471 |
| **Ridge Regression (alpha=1.0)** | R$ 3.012,19 | R$ 7.292,25 | 0.8471 |
| **Lasso Regression (alpha=0.1)** | R$ 3.004,84 | R$ 7.292,58 | 0.8471 |
| **Polynomial Features (deg=2) + Ridge** | R$ 3.742,07 | R$ 7.732,55 | 0.8281 |

### 💡 Principais Conclusões:
1. **Superação do Baseline:** Todos os modelos de regressão superaram o baseline estatístico por uma margem expressiva, reduzindo o erro médio absoluto de previsões em mais de R$ 12.280,00.
2. **Modelo Escolhido:** A **Regressão Linear** simples (e suas variantes regularizadas Ridge e Lasso) apresentou o melhor desempenho geral, explicando aproximadamente **84,7%** da variação nos preços dos automóveis.
3. **Overfitting Polinomial:** A adição de features polinomiais de grau 2 aumentou o erro no conjunto de teste (R² caiu para 0.828), sugerindo que a complexidade extra levou a um sobreajuste aos dados de treinamento.
4. **Variáveis Determinantes:** O **ano de fabricação** (positivo), a **marca** (Toyota como positiva, Fiat como negativa), a **potência em CV** (positiva) e a **quilometragem** (negativa) foram os fatores de maior peso na determinação dos preços dos carros.

---

## 📁 Estrutura do Repositório

```bash
├── Atividade_Regressao_Linear_Desafio_carros.ipynb  # Notebook com a resolução do desafio
├── Atividade_Regressao_Linear_Referencia_atualizado_validation.ipynb  # Notebook de referência (estudo de caso aluguel)
├── dataset_carros_usados_regressao_linear.csv       # Arquivo de dados de carros usados
└── README.md                                        # Este arquivo explicativo do projeto
```

---

## 🚀 Como Executar o Projeto

1. **Clone o repositório:**
   ```bash
   git clone https://github.com/seu-usuario/nome-do-repositorio.git
   cd nome-do-repositorio
   ```

2. **Crie e ative um ambiente virtual (opcional, mas recomendado):**
   ```bash
   python -m venv venv
   # No Windows:
   venv\Scripts\activate
   # No Linux/macOS:
   source venv/bin/activate
   ```

3. **Instale as dependências necessárias:**
   ```bash
   pip install numpy pandas scikit-learn matplotlib seaborn jupyter
   ```

4. **Abra o Jupyter Notebook:**
   ```bash
   jupyter notebook
   ```
   Abra o arquivo `Atividade_Regressao_Linear_Desafio_carros.ipynb` e execute as células.

---

## 🎓 Autor

Desenvolvido como atividade prática para a disciplina de Machine Learning.
