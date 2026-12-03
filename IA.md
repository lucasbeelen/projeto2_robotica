# Diário de IA

**Ferramentas:** Claude Code (código e testes) e outra IA (revisão do projeto).

**Como foi usado:** o Claude Code implementou o projeto a partir do enunciado. Depois, pedi a outra IA que
procurasse possíveis erros, verifiquei os erros apontados e pedi as correções.

## Episódios de intervenção

### 1. Escolha do robô
| Campo | Registro |
|---|---|
| Objetivo | Definir robô e simulador |
| Pedido | Ler o enunciado, entender e planejar o projeto |
| O que veio | Recomendação do RoArm-M2-S no CoppeliaSim |
| Estava correto? | Inadequado para a aplicação que eu queria |
| Como verifiquei | Comparei a recomendação com a tarefa da oficina |
| Intervenção | Defini o Franka Panda no MuJoCo, com a impressora 3D e o recipiente |

### 2. Pose impossível na cinemática inversa
| Campo | Registro |
|---|---|
| Objetivo | Não devolver resultado inválido em silêncio |
| Pedido | Corrigir a inversa, que respondia sucesso para uma pose espelhada |
| O que veio | IK sem validar a pose pedida |
| Estava correto? | Não: com det(R) = −1, o erro de orientação calculado era 0 |
| Como verifiquei | Erro apontado na revisão e conferido com uma pose espelhada |
| Intervenção | Pedi a correção; agora a IK valida a pose e recusa (`problema_da_pose`) |
| Evidência | `testes/evidencia_revisao.py`, parte 1 |

### 3. Ganho máximo da DLS
| Campo | Registro |
|---|---|
| Objetivo | Justificar o λ do cenário 2 |
| Pedido | Corrigir a conta do ganho máximo |
| O que veio | Ganho máximo 1/(2λ) = 12,5 |
| Estava correto? | Não: essa conta vale para λ fixo |
| Como verifiquei | Erro apontado na revisão; com o λ variável usado, o máximo é 1/ε = 25 |
| Intervenção | Pedi a correção da justificativa |
| Evidência | `testes/evidencia_revisao.py`, parte 2 |

### 4. Termo do espaço nulo no cenário 3
| Campo | Registro |
|---|---|
| Objetivo | Usar a redundância sem prejudicar a tarefa |
| Pedido | Corrigir o termo que piorava o cenário 3 |
| O que veio | Termo para afastar as juntas dos limites |
| Estava correto? | Não: o erro máximo era 5,00 mm com ele e 0,46 mm sem ele |
| Como verifiquei | Erro apontado na revisão; comparação com e sem o termo |
| Intervenção | Pedi a correção; o termo foi desligado |
| Evidência | `testes/evidencia_revisao.py`, parte 3; antes: `figuras/antes/cenario3_comparacao_w.png`; depois: `figuras/cenario3_comparacao_w.png` |

### 5. Classificação das singularidades
| Campo | Registro |
|---|---|
| Objetivo | Encontrar e classificar as singularidades |
| Pedido | Corrigir a família C e completar a lista |
| O que veio | Família C como de fronteira e lista incompleta |
| Estava correto? | Não: C é interna |
| Como verifiquei | Erro apontado na revisão; há solução para os dois lados da direção perdida (10 de 10 casos) |
| Intervenção | Pedi a correção e uma busca numérica |
| Evidência | `testes/parte_c_busca_singularidades.py` |

## O que a IA não fez sozinha

- Escolher o robô e a aplicação.
- Perceber os erros 2 a 5: os testes que ela escreveu passavam com eles.
