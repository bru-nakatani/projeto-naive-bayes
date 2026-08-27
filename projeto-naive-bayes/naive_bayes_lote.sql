-- ============================================================================
-- CLASSIFICADOR NAIVE BAYES EM SQL — VERSÃO EM LOTE
-- Classifica vários alunos de uma vez, lidos da tabela 'alunos_teste'
-- (importada de alunos_teste.csv). Não precisa editar nada neste arquivo
-- para classificar novos alunos — só atualize o CSV de entrada.
-- ============================================================================

-- ----------------------------------------------------------------------------
-- ETAPA 0: ALUNOS A CLASSIFICAR (tabela 'alunos_teste', importada do CSV)
-- Formato "longo" (ID_Teste, Nome, feature, valor)
-- ----------------------------------------------------------------------------
DROP TABLE IF EXISTS teste_long;
CREATE TABLE teste_long AS
SELECT ID_Teste, Nome, 'Frequencia' AS feature_name, Frequencia AS feature_value FROM alunos_teste
UNION ALL SELECT ID_Teste, Nome, 'Media_Notas', Media_Notas FROM alunos_teste
UNION ALL SELECT ID_Teste, Nome, 'Atividades_Entregues', Atividades_Entregues FROM alunos_teste
UNION ALL SELECT ID_Teste, Nome, 'Auxilio_Financeiro', Auxilio_Financeiro FROM alunos_teste
UNION ALL SELECT ID_Teste, Nome, 'Trabalha', Trabalha FROM alunos_teste
UNION ALL SELECT ID_Teste, Nome, 'Historico_Reprovacao', Historico_Reprovacao FROM alunos_teste
UNION ALL SELECT ID_Teste, Nome, 'Defasagem', Defasagem FROM alunos_teste
UNION ALL SELECT ID_Teste, Nome, 'Modalidade', Modalidade FROM alunos_teste;

-- ----------------------------------------------------------------------------
-- ETAPA 1: DOMÍNIO DE CADA FEATURE (para a suavização de Laplace)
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
-- ETAPA 2: DADOS DE TREINO EM FORMATO LONGO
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
-- ETAPA 3: PROBABILIDADES A PRIORI  P(classe)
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
-- ETAPA 4: VEROSSIMILHANÇAS  P(feature=valor | classe)  COM LAPLACE
-- ----------------------------------------------------------------------------
DROP TABLE IF EXISTS likelihood_counts;
CREATE TABLE likelihood_counts AS
SELECT feature_name, feature_value, Situacao AS classe, COUNT(*) AS contagem
FROM treino_long
GROUP BY feature_name, feature_value, Situacao;

-- ----------------------------------------------------------------------------
-- ETAPA 5: LOG-VEROSSIMILHANÇA DE CADA ALUNO DE TESTE, PARA CADA CLASSE
-- (join teste_long × priors × likelihood_counts, por ID_Teste)
-- ----------------------------------------------------------------------------
DROP TABLE IF EXISTS likelihoods_lote;
CREATE TABLE likelihoods_lote AS
SELECT tl.ID_Teste,
       tl.Nome,
       p.classe,
       tl.feature_name,
       tl.feature_value,
       LN((COALESCE(lc.contagem, 0) + 1.0) / (p.n_classe + d.V)) AS log_likelihood
FROM teste_long tl
CROSS JOIN priors p
JOIN dominio_features d
  ON d.feature_name = tl.feature_name
LEFT JOIN likelihood_counts lc
  ON lc.feature_name  = tl.feature_name
 AND lc.feature_value = tl.feature_value
 AND lc.classe        = p.classe;

-- ----------------------------------------------------------------------------
-- ETAPA 6: SCORE EM LOG-PROBABILIDADE POR (ALUNO, CLASSE)
--   log P(classe|X) ∝ log P(classe) + Σ log P(feature_i | classe)
-- ----------------------------------------------------------------------------
DROP TABLE IF EXISTS scores_lote;
CREATE TABLE scores_lote AS
SELECT ll.ID_Teste,
       ll.Nome,
       ll.classe,
       p.log_prior + SUM(ll.log_likelihood) AS log_score
FROM likelihoods_lote ll
JOIN priors p ON p.classe = ll.classe
GROUP BY ll.ID_Teste, ll.Nome, ll.classe, p.log_prior;

-- ----------------------------------------------------------------------------
-- ETAPA 7: NORMALIZAÇÃO (log-sum-exp) POR ALUNO → PROBABILIDADE 0-100%
-- Cada aluno é normalizado de forma independente (PARTITION BY ID_Teste),
-- para que as 3 classes de CADA aluno somem 100%.
-- ----------------------------------------------------------------------------
DROP TABLE IF EXISTS resultado_lote;
CREATE TABLE resultado_lote AS
WITH com_max AS (
    SELECT ID_Teste, Nome, classe, log_score,
           MAX(log_score) OVER (PARTITION BY ID_Teste) AS max_score
    FROM scores_lote
),
com_exp AS (
    SELECT ID_Teste, Nome, classe, log_score,
           EXP(log_score - max_score) AS exp_score
    FROM com_max
),
com_soma AS (
    SELECT ID_Teste, Nome, classe, log_score, exp_score,
           SUM(exp_score) OVER (PARTITION BY ID_Teste) AS soma_exp
    FROM com_exp
)
SELECT ID_Teste, Nome, classe,
       ROUND(log_score, 4) AS log_score,
       ROUND(100.0 * exp_score / soma_exp, 2) AS probabilidade_pct
FROM com_soma;

-- ----------------------------------------------------------------------------
-- ETAPA 8: SAÍDA FINAL — PROBABILIDADE DE CADA CLASSE, POR ALUNO
-- ----------------------------------------------------------------------------
SELECT ID_Teste                    AS "ID",
       Nome                        AS "Aluno",
       classe                      AS "Classe",
       probabilidade_pct || '%'    AS "Probabilidade"
FROM resultado_lote
ORDER BY ID_Teste, probabilidade_pct DESC;

-- ----------------------------------------------------------------------------
-- ETAPA 9: RECOMENDAÇÃO FINAL — 1 LINHA POR ALUNO (classe mais provável)
-- ----------------------------------------------------------------------------
SELECT r.ID_Teste                     AS "ID",
       r.Nome                         AS "Aluno",
       r.classe                       AS "Classe Prevista",
       r.probabilidade_pct || '%'     AS "Confianca",
       CASE r.classe
         WHEN 'Aprovado'  THEN 'Bom prognostico. Manter acompanhamento de rotina.'
         WHEN 'Reprovado' THEN 'RISCO ACADEMICO: reforco pedagogico e monitoria.'
         WHEN 'Abandonou' THEN 'RISCO DE EVASAO: contato da coordenacao e apoio financeiro/psicossocial.'
       END AS "Recomendacao"
FROM resultado_lote r
JOIN (
    SELECT ID_Teste, MAX(probabilidade_pct) AS max_prob
    FROM resultado_lote
    GROUP BY ID_Teste
) m ON m.ID_Teste = r.ID_Teste AND m.max_prob = r.probabilidade_pct
ORDER BY r.ID_Teste;
