"""Interface com o MuJoCo: lê as medidas e envia as velocidades de junta."""
import os

import mujoco
import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
CENA = os.path.join(AQUI, "oficina.xml")


class PandaSim:
    def __init__(self, cena=CENA):
        if not os.path.exists(cena):
            raise FileNotFoundError(f"{cena} não existe: rode  python simulacao/gerar_cena.py")
        self.m = mujoco.MjModel.from_xml_path(cena)
        self.d = mujoco.MjData(self.m)
        self.jids = [self.m.joint(f"joint{i + 1}").id for i in range(7)]
        self.qadr = np.array([self.m.jnt_qposadr[j] for j in self.jids])
        self.vadr = np.array([self.m.jnt_dofadr[j] for j in self.jids])
        self.aids = [self.m.actuator(f"vel{i + 1}").id for i in range(7)]
        self.garra = self.m.actuator("actuator8").id
        self.tcp = self.m.site("tcp").id
        self.alvo = self.m.body("alvo").mocapid[0]
        self.peca = self.m.body("peca").mocapid[0]
        self.dt = self.m.opt.timestep
        self.reset()

    def reset(self, q=None):
        mujoco.mj_resetDataKeyframe(self.m, self.d, self.m.key("home").id)
        if q is not None:
            self.d.qpos[self.qadr] = q
        self.d.ctrl[self.aids] = 0.0
        mujoco.mj_forward(self.m, self.d)

    def set_q(self, q):
        """Posiciona as juntas, sem dinâmica."""
        self.d.qpos[self.qadr] = q
        self.d.qvel[:] = 0
        mujoco.mj_forward(self.m, self.d)

    def q(self):
        return self.d.qpos[self.qadr].copy()

    def qd(self):
        return self.d.qvel[self.vadr].copy()

    def T_tcp(self):
        T = np.eye(4)
        T[:3, :3] = self.d.site_xmat[self.tcp].reshape(3, 3)
        T[:3, 3] = self.d.site_xpos[self.tcp]
        return T

    def twist_tcp(self):
        """Velocidade medida do TCP: [v; w]."""
        v = np.zeros(6)
        mujoco.mj_objectVelocity(self.m, self.d, mujoco.mjtObj.mjOBJ_SITE, self.tcp, v, 0)
        return np.concatenate([v[3:], v[:3]])  # MuJoCo devolve [ang; lin]

    def jac_mujoco(self):
        """Jacobiana do MuJoCo, para conferência."""
        jp = np.zeros((3, self.m.nv))
        jr = np.zeros((3, self.m.nv))
        mujoco.mj_jacSite(self.m, self.d, jp, jr, self.tcp)
        return np.vstack([jp[:, self.vadr], jr[:, self.vadr]])

    def comandar_velocidade(self, qd_ref):
        """Referência de velocidade de cada junta."""
        self.d.ctrl[self.aids] = qd_ref

    def garra_abrir(self, aberta=True):
        self.d.ctrl[self.garra] = 255 if aberta else 0

    def passo(self, n=1):
        mujoco.mj_step(self.m, self.d, nstep=n)

    def mover_alvo(self, p):
        self.d.mocap_pos[self.alvo] = p

    def mover_peca(self, p, quat=None):
        self.d.mocap_pos[self.peca] = p
        if quat is not None:
            self.d.mocap_quat[self.peca] = quat


class Renderizador:
    """Gera imagens da cena."""

    def __init__(self, sim, largura=960, altura=720):
        self.sim = sim
        self.r = mujoco.Renderer(sim.m, altura, largura)
        self.cam = mujoco.MjvCamera()
        mujoco.mjv_defaultFreeCamera(sim.m, self.cam)
        self.camera(azim=35, elev=-20, dist=2.0, alvo=(0.4, 0.15, 0.2))
        self.opt = mujoco.MjvOption()
        self.opt.sitegroup[1] = 1

    def camera(self, azim, elev, dist, alvo):
        self.cam.azimuth, self.cam.elevation, self.cam.distance = azim, elev, dist
        self.cam.lookat[:] = alvo

    def imagem(self):
        self.r.update_scene(self.sim.d, self.cam, self.opt)
        return self.r.render()

    def salvar(self, caminho):
        import matplotlib.pyplot as plt
        plt.imsave(caminho, self.imagem())


def desenhar_seta(renderizador, p0, p1, rgba=(1, 0, 0, 1), largura=0.012):
    """Desenha uma seta de p0 a p1."""
    r = renderizador.r
    renderizador.r.update_scene(renderizador.sim.d, renderizador.cam, renderizador.opt)
    cena = r.scene
    if cena.ngeom >= cena.maxgeom:
        return r.render()
    g = cena.geoms[cena.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3),
                        np.zeros(9), np.array(rgba, dtype=np.float32))
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, largura, np.asarray(p0, float),
                         np.asarray(p1, float))
    cena.ngeom += 1
    return r.render()
