-- ============================================================================
-- CLASSIFICADOR NAIVE BAYES EM SQL
-- Previsão da Situação do Aluno: Aprovado / Reprovado / Abandonou
-- Compatível com SQLite (usa LN() e EXP() nativos). Para PostgreSQL, troque
-- LN por LN (já é padrão) e ajuste CREATE TABLE ... AS SELECT (idêntico).
-- ============================================================================

-- ----------------------------------------------------------------------------
-- ETAPA 0: NOVO ALUNO A SER CLASSIFICADO (entrada do sistema)
-- Troque os valores abaixo para classificar outro aluno.
-- ----------------------------------------------------------------------------
DROP TABLE IF EXISTS novo_aluno;
CREATE TABLE novo_aluno AS
SELECT 'Alta'          AS Frequencia,
       'Insuficiente'   AS Media_Notas,
       'Baixo'          AS Atividades_Entregues,
       'Sem_auxilio'    AS Auxilio_Financeiro,
       'Sim'            AS Trabalha,
       'Reprovou_1x'    AS Historico_Reprovacao,
       'Defasagem_leve' AS Defasagem,
       'EAD'            AS Modalidade;

-- Formato "longo" (feature, valor) para facilitar os JOINs seguintes
DROP TABLE IF EXISTS novo_aluno_long;
CREATE TABLE novo_aluno_long AS
SELECT 'Frequencia' AS feature_name, Frequencia AS feature_value FROM novo_aluno
UNION ALL SELECT 'Media_Notas', Media_Notas FROM novo_aluno
UNION ALL SELECT 'Atividades_Entregues', Atividades_Entregues FROM novo_aluno
UNION ALL SELECT 'Auxilio_Financeiro', Auxilio_Financeiro FROM novo_aluno
UNION ALL SELECT 'Trabalha', Trabalha FROM novo_aluno
UNION ALL SELECT 'Historico_Reprovacao', Historico_Reprovacao FROM novo_aluno
UNION ALL SELECT 'Defasagem', Defasagem FROM novo_aluno
UNION ALL SELECT 'Modalidade', Modalidade FROM novo_aluno;

-- ----------------------------------------------------------------------------
-- ETAPA 1: DOMÍNIO DE CADA FEATURE (nº de categorias possíveis = "V")
-- Necessário para a suavização de Laplace. Definido a partir do esquema de
-- discretização (Etapa 3 do projeto), não apenas dos valores observados —
-- assim o modelo não quebra diante de combinações raras/ausentes no treino.
-- ----------------------------------------------------------------------------
DROP TABLE IF EXISTS dominio_features;
CREATE TABLE dominio_features (feature_name TEXT, V INTEGER);
INSERT INTO dominio_features VALUES
 ('Frequencia', 3),
 ('Media_Notas', 3),
 ('Atividades_Entregues', 3),
 ('Auxilio_Financeiro', 3),
 ('Trabalha', 2),
 ('Historico_Reprovacao', 3),
 ('Defasagem', 3),
 ('Modalidade', 3);

-- ----------------------------------------------------------------------------
-- ETAPA 2: DADOS DE TREINO EM FORMATO LONGO ("melt" da tabela alunos)
-- ----------------------------------------------------------------------------
DROP TABLE IF EXISTS treino_long;
CREATE TABLE treino_long AS
SELECT ID_Aluno, Situacao, 'Frequencia' AS feature_name, Frequencia AS feature_value FROM alunos
UNION ALL SELECT ID_Aluno, Situacao, 'Media_Notas', Media_Notas FROM alunos
UNION ALL SELECT ID_Aluno, Situacao, 'Atividades_Entregues', Atividades_Entregues FROM alunos
UNION ALL SELECT ID_Aluno, Situacao, 'Auxilio_Financeiro', Auxilio_Financeiro FROM alunos
UNION ALL SELECT ID_Aluno, Situacao, 'Trabalha', Trabalha FROM alunos
UNION ALL SELECT ID_Aluno, Situacao, 'Historico_Reprovacao', Historico_Reprovacao FROM alunos
UNION ALL SELECT ID_Aluno, Situacao, 'Defasagem', Defasagem FROM alunos
UNION ALL SELECT ID_Aluno, Situacao, 'Modalidade', Modalidade FROM alunos;

-- ----------------------------------------------------------------------------
-- ETAPA 3: PROBABILIDADES A PRIORI  P(classe) = n_classe / n_total
-- ----------------------------------------------------------------------------
DROP TABLE IF EXISTS priors;
CREATE TABLE priors AS
SELECT Situacao AS classe,
       COUNT(*) AS n_classe,
       (SELECT COUNT(*) FROM alunos) AS n_total,
       CAST(COUNT(*) AS REAL) / (SELECT COUNT(*) FROM alunos) AS prior,
       LN(CAST(COUNT(*) AS REAL) / (SELECT COUNT(*) FROM alunos)) AS log_prior
FROM alunos
GROUP BY Situacao;

-- ----------------------------------------------------------------------------
-- ETAPA 4: VEROSSIMILHANÇAS  P(feature=valor | classe)  COM SUAVIZAÇÃO DE LAPLACE
--   likelihood = (contagem(feature=valor, classe) + 1) / (n_classe + V)
-- O "+1" no numerador e "+V" no denominador evitam probabilidade zero para
-- combinações não vistas no treino (problema clássico do Naive Bayes puro).
-- ----------------------------------------------------------------------------
DROP TABLE IF EXISTS likelihood_counts;
CREATE TABLE likelihood_counts AS
SELECT feature_name, feature_value, Situacao AS classe, COUNT(*) AS contagem
FROM treino_long
GROUP BY feature_name, feature_value, Situacao;

DROP TABLE IF EXISTS likelihoods;
CREATE TABLE likelihoods AS
SELECT nl.feature_name,
       nl.feature_value,
       p.classe,
       COALESCE(lc.contagem, 0)                                   AS contagem_bruta,
       p.n_classe,
       d.V,
       (COALESCE(lc.contagem, 0) + 1.0) / (p.n_classe + d.V)      AS likelihood,
       LN((COALESCE(lc.contagem, 0) + 1.0) / (p.n_classe + d.V))  AS log_likelihood
FROM novo_aluno_long nl
CROSS JOIN priors p
JOIN dominio_features d
  ON d.feature_name = nl.feature_name
LEFT JOIN likelihood_counts lc
  ON lc.feature_name  = nl.feature_name
 AND lc.feature_value = nl.feature_value
 AND lc.classe        = p.classe;

-- ----------------------------------------------------------------------------
-- ETAPA 5: SCORE EM LOG-PROBABILIDADE POR CLASSE (evita underflow numérico)
--   log P(classe|X) ∝ log P(classe) + Σ log P(feature_i | classe)
-- Somar logs em vez de multiplicar probabilidades pequenas evita que o
-- produto de 8 termos < 1 chegue a zero por limitação de ponto flutuante.
-- ----------------------------------------------------------------------------
DROP TABLE IF EXISTS scores;
CREATE TABLE scores AS
SELECT p.classe,
       p.log_prior,
       SUM(l.log_likelihood)                    AS soma_log_likelihood,
       p.log_prior + SUM(l.log_likelihood)       AS log_score
FROM priors p
JOIN likelihoods l ON l.classe = p.classe
GROUP BY p.classe, p.log_prior;

-- ----------------------------------------------------------------------------
-- ETAPA 6: NORMALIZAÇÃO (técnica log-sum-exp) → PROBABILIDADE DE 0% A 100%
-- Subtrai-se o maior log_score antes de exponenciar (estabiliza numericamente),
-- depois normaliza dividindo pela soma para que as 3 classes somem 100%.
-- ----------------------------------------------------------------------------
DROP TABLE IF EXISTS resultado;
CREATE TABLE resultado AS
WITH max_score AS (
    SELECT MAX(log_score) AS m FROM scores
),
exp_scores AS (
    SELECT s.classe,
           s.log_score,
           EXP(s.log_score - m.m) AS exp_score
    FROM scores s, max_score m
),
soma_exp AS (
    SELECT SUM(exp_score) AS total FROM exp_scores
)
SELECT e.classe,
       e.log_score,
       ROUND(100.0 * e.exp_score / se.total, 2) AS probabilidade_pct
FROM exp_scores e, soma_exp se;

-- ----------------------------------------------------------------------------
-- ETAPA 7: SAÍDA FINAL — PROBABILIDADE DE CADA CLASSE
-- ----------------------------------------------------------------------------
SELECT classe                                   AS "Classe",
       probabilidade_pct || '%'                AS "Probabilidade",
       ROUND(log_score, 4)                      AS "Log-Score"
FROM resultado
ORDER BY probabilidade_pct DESC;

-- ----------------------------------------------------------------------------
-- ETAPA 8: RECOMENDAÇÃO DE DECISÃO
-- ----------------------------------------------------------------------------
SELECT
  (SELECT classe FROM resultado ORDER BY probabilidade_pct DESC LIMIT 1) AS "Classe Prevista",
  (SELECT probabilidade_pct FROM resultado ORDER BY probabilidade_pct DESC LIMIT 1) AS "Confianca (%)",
  CASE (SELECT classe FROM resultado ORDER BY probabilidade_pct DESC LIMIT 1)
    WHEN 'Aprovado'  THEN 'Bom prognóstico. Manter acompanhamento de rotina.'
    WHEN 'Reprovado' THEN 'RISCO ACADEMICO: recomenda-se reforco pedagogico e monitoria.'
    WHEN 'Abandonou' THEN 'RISCO DE EVASAO: recomenda-se contato da coordenacao e avaliacao de apoio financeiro/psicossocial.'
  END AS "Recomendacao";
