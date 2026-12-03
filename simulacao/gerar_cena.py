"""Gera a cena da oficina a partir do Panda do MuJoCo Menagerie.

Troca os atuadores para modo de velocidade, compensa a gravidade e cria o ponto do TCP.

Uso:  python simulacao/gerar_cena.py
"""
import os
import sys
import xml.etree.ElementTree as ET

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(AQUI))
from cinematica.panda import QD_MAX, TAU_MAX, D_TCP

KV = [300, 300, 250, 250, 40, 40, 30]  # ganhos do servo de velocidade (N·m·s/rad)


def gerar_panda():
    arv = ET.parse(os.path.join(AQUI, "franka_emika_panda", "panda.xml"))
    raiz = arv.getroot()
    raiz.set("model", "panda_velocidade")
    raiz.find("compiler").set("meshdir", "franka_emika_panda/assets")

    for corpo in raiz.iter("body"):
        corpo.set("gravcomp", "1")
        if corpo.get("name") == "hand":
            ET.SubElement(corpo, "site", name="tcp", pos=f"0 0 {D_TCP}", size="0.006",
                          rgba="1 0.2 0.2 1", group="1")

    act = raiz.find("actuator")
    garra = [a for a in act if a.get("tendon") == "split"]
    for a in list(act):
        act.remove(a)
    for i in range(7):
        ET.SubElement(act, "velocity", name=f"vel{i + 1}", joint=f"joint{i + 1}",
                      kv=str(KV[i]), ctrlrange=f"{-QD_MAX[i]} {QD_MAX[i]}",
                      forcerange=f"{-TAU_MAX[i]} {TAU_MAX[i]}")
    for g in garra:
        act.append(g)

    kf = raiz.find("keyframe")
    for k in kf:
        k.set("ctrl", "0 0 0 0 0 0 0 255")

    ET.indent(arv, space="  ")
    arv.write(os.path.join(AQUI, "panda_vel.xml"), encoding="unicode")


OFICINA = """<mujoco model="oficina_prototipagem">
  <include file="panda_vel.xml"/>
  <option timestep="0.002" integrator="implicitfast"/>
  <statistic center="0.35 0.15 0.25" extent="1.0"/>
  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3" specular="0 0 0"/>
    <global azimuth="-140" elevation="-25" offwidth="1280" offheight="720"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.35 0.45 0.55" rgb2="0 0 0" width="512" height="3072"/>
    <texture type="2d" name="piso" builtin="checker" mark="edge" rgb1="0.25 0.27 0.3" rgb2="0.2 0.22 0.25"
      markrgb="0.6 0.6 0.6" width="300" height="300"/>
    <material name="piso" texture="piso" texuniform="true" texrepeat="5 5" reflectance="0.1"/>
    <material name="madeira" rgba="0.62 0.47 0.32 1"/>
    <material name="impressora" rgba="0.15 0.15 0.17 1"/>
    <material name="vidro" rgba="0.6 0.8 0.9 0.15"/>
    <material name="mesa_imp" rgba="0.8 0.8 0.75 1"/>
    <material name="peca" rgba="1 0.55 0.0 1"/>
    <material name="caixa" rgba="0.1 0.45 0.8 1"/>
  </asset>
  <worldbody>
    <light pos="0.3 0 2.0" dir="0 0 -1" directional="true"/>
    <geom name="piso" type="plane" pos="0 0 -0.75" size="0 0 0.05" material="piso"/>

    <!-- bancada: a base do robô (frame 0) fica no tampo, z = 0 -->
    <geom name="bancada" type="box" pos="0.3 0.15 -0.025" size="0.75 0.65 0.025" material="madeira"/>
    <geom type="box" pos="0.3 0.15 -0.39" size="0.7 0.6 0.34" rgba="0.3 0.3 0.32 1" contype="0" conaffinity="0"/>

    <!-- impressora 3D de abertura frontal sobre um suporte de 10 cm -->
    <body name="impressora" pos="0.80 0 0.10">
      <geom name="imp_suporte" type="box" pos="0 0 -0.05"     size="0.18 0.18 0.05" rgba="0.45 0.45 0.48 1"/>
      <geom name="imp_fundo"  type="box" pos="0.19 0 0.20"     size="0.015 0.2 0.20" material="impressora"/>
      <geom name="imp_esq"    type="box" pos="0 0.2 0.20"      size="0.2 0.015 0.20" material="impressora"/>
      <geom name="imp_dir"    type="box" pos="0 -0.2 0.20"     size="0.2 0.015 0.20" material="impressora"/>
      <geom name="imp_teto"   type="box" pos="0 0 0.385"       size="0.2 0.2 0.015" material="impressora"/>
      <geom name="imp_base"   type="box" pos="0 0 0.025"       size="0.2 0.2 0.025" material="impressora"/>
      <geom name="imp_mesa"   type="box" pos="0 0 0.06"        size="0.15 0.15 0.01" material="mesa_imp"/>
      <geom name="imp_bico"   type="box" pos="0.05 0 0.33"     size="0.03 0.03 0.04" rgba="0.7 0.7 0.7 1" contype="0" conaffinity="0"/>
      <geom name="imp_porta"  type="box" pos="-0.205 0.19 0.20" size="0.005 0.06 0.19" material="vidro" contype="0" conaffinity="0"/>
    </body>

    <!-- peça impressa (mocap) -->
    <body name="peca" mocap="true" pos="0.70 0 0.195">
      <geom name="peca" type="box" size="0.02 0.02 0.025" material="peca" contype="0" conaffinity="0"/>
    </body>

    <!-- recipiente de armazenamento -->
    <body name="recipiente" pos="0.05 0.55 0">
      <geom type="box" pos="0 0 0.005"     size="0.12 0.12 0.005" material="caixa"/>
      <geom type="box" pos="0.115 0 0.07"  size="0.005 0.12 0.07" material="caixa"/>
      <geom type="box" pos="-0.115 0 0.07" size="0.005 0.12 0.07" material="caixa"/>
      <geom type="box" pos="0 0.115 0.07"  size="0.12 0.005 0.07" material="caixa"/>
      <geom type="box" pos="0 -0.115 0.07" size="0.12 0.005 0.07" material="caixa"/>
    </body>

    <!-- marcador da referência x_d(t) (visual) -->
    <body name="alvo" mocap="true" pos="0.4 0 0.4">
      <geom type="sphere" size="0.008" rgba="0 1 0 0.6" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
</mujoco>
"""


if __name__ == "__main__":
    gerar_panda()
    with open(os.path.join(AQUI, "oficina.xml"), "w", encoding="utf-8") as f:
        f.write(OFICINA)
    print("ok: simulacao/panda_vel.xml e simulacao/oficina.xml")
