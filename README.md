# Cinemática e controle de velocidade do Franka Emika Panda

**ECOM062 · Robótica · IC/UFAL · 2026.2 · Projeto 2**

Modelagem cinemática e controle de velocidade de um robô de 7 juntas no **MuJoCo**. A aplicação é uma
oficina de prototipagem: o robô retira uma peça de dentro de uma impressora 3D e a leva até o recipiente.

![O robô nas etapas da tarefa](figuras/cenario3_instantaneos.png)

Detalhes no [relatório](RELATORIO.md). O uso de IA está no [IA.md](IA.md).

## Resultados

| Parte | Verificação | Resultado |
|---|---|---|
| A | Cinemática direta × simulador, 25 configurações | 7,6·10⁻¹³ mm e 2,0·10⁻⁶° (critério: 1 mm e 0,5°) |
| B | Ida e volta da inversa, N = 200 | 100 % de sucesso, erro máximo de 10⁻³ mm |
| C | Jacobiana × diferenças finitas, 21 configurações | diferença máxima de 2,2·10⁻¹⁰ |
| D1 | Reta com perfil trapezoidal | erro máximo de 0,29 mm |
| D2 | Pseudo-inversa × DLS na singularidade | erro máximo de 119 mm × 32,9 mm |
| D3 | Tarefa da oficina, sem × com espaço nulo | erro máximo de 52,2 mm × 0,46 mm |

## Instalação

Requer Python 3.10 ou mais novo. O MuJoCo é instalado pelo `pip`, e o modelo do Panda já está no repositório.

```powershell
git clone https://github.com/lucasbeelen/projeto2_robotica.git
cd projeto2_robotica
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

## Como rodar

Tudo de uma vez, com os vídeos (cerca de 8 minutos):

```powershell
.venv\Scripts\python rodar_tudo.py --video
```

Cada parte separadamente (use `.venv\Scripts\python` no lugar de `python`):

| Parte | Comando |
|---|---|
| Gerar a cena | `python simulacao/gerar_cena.py` |
| A: cinemática direta | `python testes/parte_a_fk_validacao.py` |
| B: cinemática inversa | `python testes/parte_b_ik.py` |
| C: jacobiana, singularidades e w | `python testes/parte_c_diferencial.py` |
| C: busca de singularidades (4 min) | `python testes/parte_c_busca_singularidades.py` |
| D: cenário 1 | `python cenarios/cenario1.py` |
| D: cenário 2 | `python cenarios/cenario2.py` |
| D: cenário 3 | `python cenarios/cenario3.py` |
| Evidência das correções | `python testes/evidencia_revisao.py` |

Nos cenários, `--ver` abre o visualizador do MuJoCo e `--video` grava a simulação ao lado dos gráficos.

## Parte A: cinemática direta

DH modificado (Craig), validado contra o MuJoCo em 25 configurações: home, os 14 limites de junta e 10 aleatórias.

## Parte B: cinemática inversa

Método numérico (DLS iterativo), com respeito aos limites de junta. Entre as várias soluções, o código escolhe a
mais próxima da configuração atual. Pose inválida ou inalcançável é recusada, com o motivo.

![Posturas diferentes para a mesma pose da garra](figuras/parte_b_solucoes.png)

## Parte C: cinemática diferencial

Jacobiana geométrica 6×7, no referencial da base. A análise inclui singularidades, manipulabilidade e elipsoides.

| Singularidade A (a seta é a direção perdida) | Mapa de manipulabilidade |
|---|---|
| ![Braço esticado](figuras/parte_c_singularidade_A.png) | ![Mapa de w](figuras/parte_c_mapa_w.png) |

![Elipsoides de manipulabilidade](figuras/parte_c_elipsoides.png)

## Parte D: controle de velocidade

As juntas são comandadas em velocidade, em malha fechada, com o estado medido no simulador:

$$\dot{q} = J^{\#}(q)\,\big(\dot{x}_d + K(x_d - x)\big) + (I - J^{+}J)\,\dot{q}_0$$

O último termo, no espaço nulo, é usado só no cenário 3.

- Juntas em modo de velocidade: atuadores `<velocity>` do MuJoCo, com os limites de velocidade e torque da folha de dados.
- Limite de posição: a junta é freada ao se aproximar do limite.
- Limite de velocidade: o vetor q̇ inteiro é escalonado, o que preserva a direção do movimento.

### Cenário 1: reta com velocidade controlada

Reta de 0,5 m a 0,10 m/s, com a garra para baixo e longe de singularidades.
Vídeo: [video_cenario1.mp4](figuras/video_cenario1.mp4)

![Gráficos do cenário 1](figuras/cenario1.png)

### Cenário 2: passagem pela singularidade

A referência vai 1 cm além do alcance. A pseudo-inversa pede 10 291 rad/s; a DLS pede 6,8 rad/s, que o
controlador ainda reduz ao limite. O custo da DLS é demorar a sair da singularidade.
Vídeos: [pseudo-inversa](figuras/video_cenario2_pinv.mp4) · [DLS](figuras/video_cenario2_dls.mp4)

![Pseudo-inversa e DLS](figuras/cenario2_comparacao.png)

Figuras completas: [pseudo-inversa](figuras/cenario2_pinv.png) · [DLS](figuras/cenario2_dls.png) ·
[trajetória no mapa de w](figuras/cenario2_mapa_w.png)

### Cenário 3: retirar a peça da impressora

Dentro da impressora importa o caminho inteiro da garra, por isso o controle é em velocidade. A sétima
junta é usada no espaço nulo para aumentar w durante a tarefa.
Vídeos: [sem espaço nulo](figuras/video_cenario3_sem_nulo.mp4) · [com espaço nulo](figuras/video_cenario3_com_nulo.mp4)

![Efeito do espaço nulo](figuras/cenario3_comparacao_w.png)

Figuras completas: [sem espaço nulo](figuras/cenario3_sem_nulo.png) · [com espaço nulo](figuras/cenario3_com_nulo.png)

## Estrutura do repositório

```text
projeto2_robotica/
├── cinematica/      fkine, ikine, jacobiana e manipulabilidade
├── simulacao/       cena do MuJoCo e interface com o simulador
├── cenarios/        trajetórias, controle, cenários 1 a 3, gráficos e vídeos
├── testes/          validações das Partes A, B e C e evidências
├── figuras/         gráficos e vídeos
├── RELATORIO.md     relatório
├── IA.md            diário de IA
├── requirements.txt
└── rodar_tudo.py    executa o projeto inteiro
```

## Créditos

Modelo do Panda: [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), licença Apache-2.0.
