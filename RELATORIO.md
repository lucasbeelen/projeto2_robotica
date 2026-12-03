# Projeto 2: relatório de cinemática e controle de velocidade do Panda (MuJoCo)

**Robô:** Franka Emika Panda, 7 juntas R. **Simulador:** MuJoCo 4.1 (modelo do MuJoCo Menagerie).
**Aplicação:** retirar a peça de uma impressora 3D de abertura frontal e guardá-la num
recipiente.

## Parte A: Cinemática direta

**Convenção:** DH modificado (Craig), igual à da Franka: `T(i-1,i) = Rx(α) Tx(a) Rz(θ) Tz(d)`.

| i | a(i−1) [m] | d(i) [m] | α(i−1) | θ(i) |
|---|---|---|---|---|
| 1 | 0 | 0,333 | 0 | q1 |
| 2 | 0 | 0 | −π/2 | q2 |
| 3 | 0 | 0,316 | +π/2 | q3 |
| 4 | 0,0825 | 0 | +π/2 | q4 |
| 5 | −0,0825 | 0,384 | −π/2 | q5 |
| 6 | 0 | 0 | +π/2 | q6 |
| 7 | 0,088 | 0 | +π/2 | q7 |
| flange → TCP | — | 0,107, depois Rz(−π/4), depois 0,1034 | — | — |

**Validação:** 25 configurações (home, cada junta em cada limite = 14, e 10 aleatórias). Pose do
TCP calculada × pose do site `tcp` no MuJoCo. Trecho (tabela completa em `figuras/dados/parte_a_fk.csv`):

| configuração | p calculada (m) | p MuJoCo (m) | erro pos. (mm) | erro ori. (°) |
|---|---|---|---|---|
| home | (0,5545; 0,0000; 0,5211) | (0,5545; 0,0000; 0,5211) | 3,2e-13 | 2,0e-06 |
| q1 = mín | (−0,5380; −0,1341; 0,5211) | (−0,5380; −0,1341; 0,5211) | 1,9e-13 | 2,0e-06 |
| q4 = mín | (−0,0122; 0,0000; 0,1692) | (−0,0122; 0,0000; 0,1692) | 2,0e-13 | 2,0e-06 |
| q4 = máx | (0,2430; 0,0000; 1,1109) | (0,2430; 0,0000; 1,1109) | 2,8e-13 | 2,0e-06 |
| q6 = máx | (0,5884; 0,0000; 0,9243) | (0,5884; 0,0000; 0,9243) | 5,0e-13 | 2,0e-06 |
| aleatória 1 | (−0,2874; −0,6366; 0,1797) | (−0,2874; −0,6366; 0,1797) | 7,6e-13 | 2,0e-06 |
| aleatória 3 | (0,3193; −0,2781; 0,1485) | (0,3193; −0,2781; 0,1485) | 2,5e-13 | 2,0e-06 |

**Máximos nas 25:** 7,6·10⁻¹³ mm e 2,0·10⁻⁶° (critério: 1 mm e 0,5°). O erro de
orientação vem do quatérnio da mão, arredondado no XML.

## Parte B: Cinemática inversa (numérica, DLS iterativo)

`dq = Jᵀ(JJᵀ + λ²I)⁻¹ e`, com λ = 0,3·‖e‖, respeito aos limites de junta e reinícios aleatórios quando não
converge. Pose inválida ou inalcançável retorna `sucesso=False` com o motivo.

| teste de ida e volta (N = 200, chute = home) | resultado |
|---|---|
| taxa de sucesso | **100 %** |
| erro máximo de fkine(ikine(T)) | 1,0·10⁻³ mm / 5,7·10⁻⁴° |
| iterações (tentativa que convergiu): média / mediana / máx | 33,7 / 16 / 258 |
| casos que precisaram reiniciar | 46 de 200 (máx. 15 reinícios) |
| soluções dentro dos limites | 100 % |

* **Inalcançável:** recusada, com o motivo.
* **Limites de junta:** de 60 poses geradas com uma junta além do limite, 52 tiveram outra solução válida e 8
  foram recusadas. Nenhuma solução saiu dos limites.
* **Múltiplas soluções** (`figuras/parte_b_solucoes.png`): 25 posturas para a mesma pose. O código escolhe a
  mais próxima da configuração atual.

## Parte C: Cinemática diferencial

**Jacobiana:** geométrica, 6×7, **frame da base**, linhas [v; ω] do TCP. Comparada com diferenças
finitas centrais de fkine (máx. |ΔJ| = 2,2·10⁻¹⁰) e com `mj_jacSite` do MuJoCo (2,4·10⁻¹⁵), em 21
configurações.

**Singularidades.** Principais famílias (σmin ≤ 5·10⁻¹⁶ em 2000 configurações das famílias A, B e C):

| família | condição | tipo | interpretação física / direção perdida |
|---|---|---|---|
| **A** braço esticado | q4 = q4* = −0,467 rad e q5 = 0 | **fronteira** | ombro, cotovelo e punho ficam colineares; some a direção radial ombro→punho. Com a mão alinhada (q6 = 2,957), o TCP fica no alcance máximo, 0,947 m |
| **A′** | q5 = ±π/2, q4 = g(q6) (≈ −0,428 para q6 ≈ 1,6) | caso do grupo D | quase na direção radial |
| **B** ombro no plano | q2 = 0, q3 = ±π/2 e q5 = 0 | **interna** | só as juntas 4 e 6 movem a ferramenta no plano do braço: duas juntas para três movimentos |
| **C** ombro e cotovelo em zero | q2 = 0 e q4 = 0 | **interna** | há solução nos dois sentidos da direção perdida; fora dos limites de junta |

Uma busca numérica dentro dos limites (`testes/parte_c_busca_singularidades.py`) achou 239 singularidades,
em três grupos: **A**; **D** (q5 = ±π/2, com uma relação entre q4 e q6); e **E** (q2 = 0, com uma relação
entre as outras juntas). B e C pertencem ao E, e A′ ao D. Em D e E há casos de fronteira e internos. É uma
evidência numérica, não uma prova. A e B no simulador: `figuras/parte_c_singularidade_{A,B}.png`.

**Manipulabilidade** (`figuras/parte_c_mapa_w.png`, `parte_c_elipsoides.png`):

| configuração | w | κ | σmin | J linear: w / κ |
|---|---|---|---|---|
| bem condicionada (home) | 0,0898 | 12,7 | 0,147 | 0,183 / 2,6 |
| intermediária (q4 = −1,1; mão alinhada) | 0,0293 | 22,4 | 0,090 | 0,129 / 9,7 |
| perto da singularidade (A + mão alinhada) | 0,0016 | 280 | 0,0073 | 0,0071 / 124 |

No elipsoide quase singular, o semi-eixo radial cai para 0,009 (m/s)/(rad/s), contra 0,307
na bem condicionada e 0,115 na intermediária. Os mapas mostram
A, A′ e B. Como a J 6×7 mistura m/s e rad/s, a tabela traz também a J linear.

## Parte D: Controle de velocidade (resolved-rate) no MuJoCo

`q̇ = J#(q)(ẋd + K(xd − x)) [+ (I − J⁺J) q̇₀]`, com K = 8 s⁻¹ para posição e orientação, erro de
orientação = log(Rd·Rᵀ) e controle a 500 Hz. Juntas em **modo de velocidade** (atuadores
`<velocity>` do MuJoCo). Limites da folha de dados: q̇max = 2,175 / 2,61 rad/s; posições como na
Parte B. Os gráficos usam valores medidos.

| | Cenário 1 (reta) | Cen. 2 pinv | Cen. 2 DLS | Cen. 3 sem nulo | Cen. 3 com nulo |
|---|---|---|---|---|---|
| erro pos. máx / RMS [mm] | 0,29 / 0,10 | 119 / 32,7 | 32,9 / 7,4 | 52,2 / 12,0 | **0,46 / 0,17** |
| erro ori. máx [°] | 0,045 | 17,5 | 0,32 | 7,7 | 0,21 |
| max \|q̇\| pedido pela lei [rad/s] | 0,21 | **10 291** | **6,8** | 1,29 | 1,20 |
| max \|q̇\| medido / q̇max | 0,08 | 1,07 | 1,00 | 0,48 | 0,45 |
| w mínimo | 0,066 | 7·10⁻⁷ | 9·10⁻⁶ | 0,016 | 0,030 |
| tempo freando em limite de posição | 0 % | 10,8 % | 0 % | 10,2 % | 0 % |

**Cenário 1.** Reta de 0,5 m com perfil trapezoidal (0,10 m/s), longe de singularidades (σmin ≥ 0,20). A
velocidade medida segue a desejada e as juntas usam no máximo 8 % do limite (`cenario1.png`).

**Cenário 2.** A referência vai em linha reta até 1 cm além do alcance e volta, passando pela família A.
Com a **pseudo-inversa**, o ganho 1/σ dispara: a lei pede 10 291 rad/s e o braço se debate. A velocidade
medida passa 7 % do limite, mesmo com o comando saturado. A **DLS** usa λ² = λmax²(1 − (σmin/ε)²) para
σmin < ε, com ε = λmax = 0,04, abaixo do σmin normal de trabalho (0,1–0,2). O ganho máximo é 1/ε = 25. O
erro cai para 33 mm, dos quais 10 mm são inalcançáveis. O custo é demorar a sair da singularidade na volta
(`cenario2_comparacao.png`, `cenario2_mapa_w.png`).

**Cenário 3.** Aproximação, inserção em reta a 0,05 m/s, pega, retirada, transporte e soltura. Exige controle
de velocidade porque importa o caminho da garra dentro da impressora. O que revelou sobre o robô:
1. Com a garra horizontal e baixa, q4 e q5 chegavam aos limites. Por isso a garra entra a 45°.
2. O controle não troca de ramo de solução: a postura inicial importa.
3. A redundância, usada no espaço nulo (q̇₀ = 4∇w), reduz o erro máximo de 52 para 0,46 mm
   (`cenario3_comparacao_w.png`).

## Limitações

* A peça acompanha a garra por `mocap`; o contato da pega não é simulado.
* O MuJoCo é um modelo ideal, sem atraso de comunicação.
* O ganho do espaço nulo foi ajustado por teste.
